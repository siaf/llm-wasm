# Page corpus: sources and licenses

The pages in this directory are unmodified copies, fetched on 2026-12-08 by `scripts/fetch-pages.mjs`, used as
benchmark inputs (the large-HTML browser use cases and the tokenizer microbenchmark). Their licenses are those of the
sources, not this repository's MIT license. Pages not stored here (no license to redistribute, or only needed as a
tokenizer source) are listed in `manifest.json` with `commit: false`; the script fetches them into `cache/`
(git-ignored) and checks the recorded sha256.

| file | source | license | attribution |
|---|---|---|---|
| `wiki-wwii.html` | [en.wikipedia.org, World War II, revision 1390257334](https://en.wikipedia.org/w/index.php?title=World_War_II&oldid=1390257334) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | Wikipedia contributors, "World War II" |
| `wiki-eiffel.html` | [en.wikipedia.org, Eiffel Tower, revision 1388342093](https://en.wikipedia.org/w/index.php?title=Eiffel_Tower&oldid=1388342093) | CC BY-SA 4.0 | Wikipedia contributors, "Eiffel Tower" |
| `wiki-population.html` | [en.wikipedia.org, List of countries and dependencies by population, revision 1390277414](https://en.wikipedia.org/w/index.php?title=List_of_countries_and_dependencies_by_population&oldid=1390277414) | CC BY-SA 4.0 | Wikipedia contributors |
| `wiki-elements.html` | [en.wikipedia.org, List of chemical elements, revision 1384916014](https://en.wikipedia.org/w/index.php?title=List_of_chemical_elements&oldid=1384916014) | CC BY-SA 4.0 | Wikipedia contributors |
| `wiki-vpt-archive.html` | [en.wikipedia.org, Wikipedia:Village pump (technical)/Archive 220, revision 1296536706](https://en.wikipedia.org/w/index.php?title=Wikipedia:Village_pump_(technical)/Archive_220&oldid=1296536706) | CC BY-SA 4.0 | Wikipedia contributors (each post signed in the page) |
| `zhwiki-eiffel.html` | [zh.wikipedia.org, 艾菲爾鐵塔, revision 95790004](https://zh.wikipedia.org/w/index.php?title=%E8%89%BE%E8%8F%B2%E7%88%BE%E9%90%B5%E5%A1%94&oldid=95790004) | CC BY-SA 4.0 | 维基百科贡献者 (Wikipedia contributors), "艾菲爾鐵塔" |
| `wikinews-monta.html` | [en.wikinews.org, Monta publishes its 2025 EV charger ranking, revision 5024651](https://en.wikinews.org/w/index.php?title=Monta_publishes_its_2025_EV_charger_ranking,_including_hardware_performance&oldid=5024651) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (the page footer also cites CC BY 2.5 for older content) | Wikinews contributors |
| `mdn-array.html` | [MDN Web Docs, Array](https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Array) | prose [CC BY-SA 2.5](https://creativecommons.org/licenses/by-sa/2.5/), code samples CC0 | Mozilla Contributors |
| `mdn-fetch.html` | [MDN Web Docs, Using the Fetch API](https://developer.mozilla.org/en-US/docs/Web/API/Fetch_API/Using_Fetch) | prose CC BY-SA 2.5, code samples CC0 | Mozilla Contributors |
| `gutenberg-moby-dick.html` | [Project Gutenberg eBook #2701](https://www.gutenberg.org/ebooks/2701) | public domain in the USA (the Project Gutenberg License text is included in the file) | Herman Melville, "Moby Dick; Or, The Whale" |

Fetched only (`cache/`): `books-toscrape` (<https://books.toscrape.com/>, a scraping sandbox without a stated
license: product listing), `gutenberg-hlm` (Project Gutenberg eBook #24264, 紅樓夢 by Cao Xueqin, public domain: CJK
source text for the tokenizer microbenchmark).
