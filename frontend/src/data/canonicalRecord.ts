// Match json.dumps(record, sort_keys=True) in simple/ovl.py. JSON.stringify
// alone loses Python's whitespace, ASCII escapes, key order and int/float distinction.
const quote = (value: string): string =>
  JSON.stringify(value).replace(/[\u007f-\uffff]/g, c => '\\u' + c.charCodeAt(0).toString(16).padStart(4, '0'));

function keyOrder(a: string, b: string): number {
  const left = Array.from(a), right = Array.from(b);
  for (let i = 0; i < Math.min(left.length, right.length); i++) {
    const difference = left[i].codePointAt(0)! - right[i].codePointAt(0)!;
    if (difference) return difference;
  }
  return left.length - right.length;
}

function numberText(value: number, source: string | undefined): string {
  // The source distinguishes 1.0 from 1 and lets us keep large integers exactly.
  if (!source) throw new Error('The browser cannot read original JSON number tokens');
  if (!/[.eE]/.test(source)) return source === '-0' ? '0' : source;
  if (!Number.isFinite(value)) throw new Error('Non-finite number');
  if (Object.is(value, -0)) return '-0.0';
  const [mantissa, exponentText] = value.toExponential().split('e');
  const exponent = Number(exponentText);
  if (exponent < -4 || exponent >= 16) {
    return mantissa + 'e' + (exponent < 0 ? '-' : '+') + String(Math.abs(exponent)).padStart(2, '0');
  }
  const text = value.toString();
  return text.includes('.') ? text : text + '.0';
}

// Older browsers may support a reviver but not its original number token context.
export function supportsCanonicalNumberTokens(): boolean {
  let supported = false;
  JSON.parse('1.0', (_key, value: unknown, context?: { source?: string }) => {
    supported = context?.source === '1.0';
    return value;
  });
  return supported;
}

export function canonicalRecord(line: string): string {
  // The reviver serializes children first. Using the source token avoids
  // silently treating an integer written as a float as the same hashed value.
  return JSON.parse(line, (_key, value: unknown, context?: { source?: string }) => {
    if (typeof value === 'number') return numberText(value, context?.source);
    if (typeof value === 'string') return quote(value);
    if (value === null || typeof value === 'boolean') return String(value);
    if (Array.isArray(value)) return '[' + value.join(', ') + ']';
    const object = value as Record<string, string>;
    return '{' + Object.keys(object).sort(keyOrder).map(key => quote(key) + ': ' + object[key]).join(', ') + '}';
  }) as string;
}
