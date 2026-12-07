// Vision oracle for tests: llama.cpp's libmtmd (same commit as the reference sources) on a raw RGB
// image. Prints JSON: the prompt's chunks (text token ids / image token grid), the encode time, the
// top logits after the prompt and greedy tokens; the image embeddings go to embd.bin (raw f32).
// Build (WSL, against a llama.cpp release + the source tree of the same commit):
//   g++ -O2 -std=c++17 mtmd-oracle.cpp -I$SRC/include -I$SRC/ggml/include -I$SRC/tools/mtmd \
//       -L$REL -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,$REL -o mtmd-oracle
// Usage: mtmd-oracle model.gguf mmproj.gguf image.rgb W H "prompt with <__media__>"|@prompt.txt n_predict embd.bin [threads]
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static void quiet(ggml_log_level level, const char * text, void *) { if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr); }

int main(int argc, char ** argv) {
    if (argc < 9) { fprintf(stderr, "usage: %s model mmproj image.rgb W H prompt n_predict embd.bin [threads]\n", argv[0]); return 1; }
    const int W = atoi(argv[4]), H = atoi(argv[5]), n_predict = atoi(argv[7]);
    const int threads = argc > 9 ? atoi(argv[9]) : 4;
    llama_log_set(quiet, nullptr);
    mtmd_log_set(quiet, nullptr);
#ifdef BACKEND_DIR
    ggml_backend_load_all_from_path(BACKEND_DIR); // the CPU backends of the release the oracle links
#else
    ggml_backend_load_all();
#endif

    std::vector<unsigned char> rgb((size_t) W * H * 3);
    FILE * f = fopen(argv[3], "rb");
    if (!f || fread(rgb.data(), 1, rgb.size(), f) != rgb.size()) { fprintf(stderr, "bad image\n"); return 1; }
    fclose(f);

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 8192; cp.n_batch = 4096; cp.n_ubatch = 4096; cp.n_threads = threads; cp.n_threads_batch = threads;
    llama_context * lctx = llama_init_from_model(model, cp);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    mtmd_context_params mcp = mtmd_context_params_default();
    mcp.use_gpu = false; mcp.n_threads = threads; mcp.print_timings = false; mcp.warmup = false;
    mtmd_context * mctx = mtmd_init_from_file(argv[2], model, mcp);
    if (!mctx) { fprintf(stderr, "mmproj load failed\n"); return 1; }

    mtmd_bitmap * bmp = mtmd_bitmap_init(W, H, rgb.data());
    // prompt: the text, or @file (multi-line prompts survive no command line)
    std::string prompt = argv[6];
    if (prompt[0] == '@') {
        FILE * pf = fopen(prompt.c_str() + 1, "rb");
        if (!pf) { fprintf(stderr, "bad prompt file\n"); return 1; }
        prompt.clear();
        for (int ch; (ch = fgetc(pf)) != EOF;) prompt += (char) ch;
        fclose(pf);
    }
    mtmd_input_text txt{};
    txt.text = prompt.c_str();
    txt.text_len = prompt.size();
    txt.add_special = false;
    txt.parse_special = true;
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_bitmap * bmps[1] = { bmp };
    if (int rc = mtmd_tokenize(mctx, chunks, &txt, bmps, 1)) { fprintf(stderr, "tokenize failed (%d), context marker [%s], prompt %zu bytes\n", rc, mtmd_get_marker(mctx), prompt.size()); return 1; }

    printf("{\"chunks\":[");
    double encode_ms = 0;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
        const mtmd_input_chunk * c = mtmd_input_chunks_get(chunks, i);
        if (i) printf(",");
        if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n = 0;
            const llama_token * t = mtmd_input_chunk_get_tokens_text(c, &n);
            printf("{\"text\":[");
            for (size_t j = 0; j < n; j++) printf("%s%d", j ? "," : "", t[j]);
            printf("]}");
        } else {
            const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(c);
            const size_t n = mtmd_image_tokens_get_n_tokens(it);
            const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(it, 0, n - 1);
            auto t0 = std::chrono::steady_clock::now();
            if (mtmd_encode_chunk(mctx, c) != 0) { fprintf(stderr, "encode failed\n"); return 1; }
            encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const int n_embd = llama_model_n_embd_inp(model);
            FILE * o = fopen(argv[8], "wb");
            fwrite(mtmd_get_output_embd(mctx), sizeof(float), n * n_embd, o);
            fclose(o);
            printf("{\"image\":{\"n_tokens\":%zu,\"nx\":%u,\"ny\":%u,\"n_pos\":%d,\"n_embd\":%d}}", n, last.x + 1, last.y + 1,
                   mtmd_image_tokens_get_n_pos(it), n_embd);
        }
    }
    printf("],\"encode_ms\":%.1f", encode_ms);

    llama_pos n_past = 0;
    if (mtmd_helper_eval_chunks(mctx, lctx, chunks, 0, 0, 4096, true, &n_past) != 0) { fprintf(stderr, "eval failed\n"); return 1; }
    printf(",\"n_past\":%d", n_past);

    const int nv = llama_vocab_n_tokens(vocab);
    std::vector<int> gen;
    std::vector<int> idx(nv);
    for (int step = 0; step <= n_predict; step++) {
        const float * lg = llama_get_logits_ith(lctx, -1);
        for (int i = 0; i < nv; i++) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + 20, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
        if (step == 0) {
            printf(",\"top\":[");
            for (int k = 0; k < 20; k++) printf("%s[%d,%.6f]", k ? "," : "", idx[k], lg[idx[k]]);
            printf("]");
        }
        if (step == n_predict) break;
        llama_token tok = idx[0];
        gen.push_back(tok);
        if (llama_vocab_is_eog(vocab, tok)) break;
        llama_batch b = llama_batch_get_one(&tok, 1);
        llama_pos p = n_past; // text token: expanded to [p, p, p, 0] for M-RoPE
        b.pos = &p;
        if (llama_decode(lctx, b) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
        n_past++;
    }
    printf(",\"greedy\":[");
    for (size_t i = 0; i < gen.size(); i++) printf("%s%d", i ? "," : "", gen[i]);
    printf("],\"text\":\"");
    for (int t : gen) {
        char buf[256];
        int n = llama_token_to_piece(vocab, t, buf, sizeof buf, 0, false);
        for (int i = 0; i < n; i++) {
            unsigned char ch = buf[i];
            if (ch == '"' || ch == '\\') printf("\\%c", ch);
            else if (ch == '\n') printf("\\n");
            else if (ch < 0x20) printf("\\u%04x", ch);
            else putchar(ch);
        }
    }
    printf("\"}\n");
    mtmd_bitmap_free(bmp);
    mtmd_input_chunks_free(chunks);
    mtmd_free(mctx);
    llama_free(lctx);
    llama_model_free(model);
    return 0;
}
