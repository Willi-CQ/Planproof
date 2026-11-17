// PlanProof's local JSON-lines GGUF worker. No network or provider calls.
import { createInterface } from 'node:readline';
import { pathToFileURL } from 'node:url';

const [modelPath, runtimeModule] = process.argv.slice(2);
const { getLlama, LlamaCompletion } = await import(pathToFileURL(runtimeModule).href);
const llama = await getLlama({ gpu: false });
const model = await llama.loadModel({ modelPath });
const context = await model.createContext({ contextSize: 4096, threads: 2 });
const completion = new LlamaCompletion({ contextSequence: context.getSequence() });
const grammars = new Map();
function supportedSchema(schema) {
  if (schema.enum) return { enum: schema.enum };
  if (schema.type === 'object') return { type: 'object', properties: Object.fromEntries(
    Object.entries(schema.properties).map(([key, value]) => [key, supportedSchema(value)])),
  };
  if (schema.type === 'array') return { type: 'array', items: supportedSchema(schema.items) };
  return { type: schema.type };
}
const lines = createInterface({ input: process.stdin, crlfDelay: Infinity });
for await (const line of lines) {
  try {
    const { prompt, schema } = JSON.parse(line);
    const tokens = model.tokenize(prompt, true);
    if (tokens.length > 3500) throw new Error('ContextLimit');
    const key = JSON.stringify(schema);
    if (!grammars.has(key)) {
      if (grammars.size > 8) grammars.clear();
      grammars.set(key, await llama.createGrammarForJsonSchema(supportedSchema(schema)));
    }
    const text = await completion.generateCompletion(tokens, {
      grammar: grammars.get(key), maxTokens: 320, temperature: 0,
    });
    process.stdout.write('PLANPROOF_JSON:' + JSON.stringify({ ok: true, call: JSON.parse(text) }) + '\n');
  } catch {
    process.stdout.write('PLANPROOF_JSON:' + JSON.stringify({ ok: false, error: 'InvalidCompletion' }) + '\n');
  }
}
