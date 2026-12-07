// Minimal JSON-schema validator for tool arguments (the subset json-grammar.js constrains to),
// used to report bad unconstrained calls and to score the eval. Returns a list of error strings.

const typeOf = (v) => (v === null ? 'null' : Array.isArray(v) ? 'array' : Number.isInteger(v) ? 'integer' : typeof v);

export function validate(value, schema, root = schema, path = '$') {
  if (schema === true || schema == null) return [];
  if (schema === false) return [`${path}: not allowed`];
  if (schema.$ref) {
    const m = /^#\/(\$defs|definitions)\/(.+)$/.exec(schema.$ref);
    const target = m && root?.[m[1]]?.[decodeURIComponent(m[2])];
    return target ? validate(value, target, root, path) : [`${path}: unresolved $ref ${schema.$ref}`];
  }
  const errs = [];
  if (schema.allOf) for (const s of schema.allOf) errs.push(...validate(value, s, root, path));
  const alts = schema.anyOf ?? schema.oneOf;
  if (alts && !alts.some((s) => !validate(value, s, root, path).length)) errs.push(`${path}: matches no alternative`);
  if ('const' in schema && JSON.stringify(value) !== JSON.stringify(schema.const)) errs.push(`${path}: must be ${JSON.stringify(schema.const)}`);
  if (Array.isArray(schema.enum) && !schema.enum.some((e) => JSON.stringify(e) === JSON.stringify(value))) {
    errs.push(`${path}: must be one of ${schema.enum.map((e) => JSON.stringify(e)).join(', ')}`);
  }
  let type = schema.type;
  if (!type && schema.properties) type = 'object';
  if (type) {
    const t = typeOf(value), types = Array.isArray(type) ? type : [type];
    if (!types.some((x) => x === t || (x === 'number' && t === 'integer'))) return [...errs, `${path}: expected ${types.join('|')}, got ${t}`];
  }
  const t = typeOf(value);
  if (t === 'object') {
    const props = schema.properties ?? {};
    for (const k of schema.required ?? []) if (!(k in value)) errs.push(`${path}: missing required "${k}"`);
    for (const [k, v] of Object.entries(value)) {
      if (props[k]) errs.push(...validate(v, props[k], root, `${path}.${k}`));
      else if (schema.additionalProperties === false) errs.push(`${path}: unexpected property "${k}"`);
      else if (typeof schema.additionalProperties === 'object') errs.push(...validate(v, schema.additionalProperties, root, `${path}.${k}`));
    }
  } else if (t === 'array') {
    if (schema.minItems != null && value.length < schema.minItems) errs.push(`${path}: fewer than ${schema.minItems} items`);
    if (schema.maxItems != null && value.length > schema.maxItems) errs.push(`${path}: more than ${schema.maxItems} items`);
    if (schema.items) value.forEach((v, i) => errs.push(...validate(v, schema.items, root, `${path}[${i}]`)));
  } else if (t === 'integer' || t === 'number') {
    if (schema.minimum != null && value < schema.minimum) errs.push(`${path}: below minimum ${schema.minimum}`);
    if (schema.maximum != null && value > schema.maximum) errs.push(`${path}: above maximum ${schema.maximum}`);
  }
  return errs;
}
