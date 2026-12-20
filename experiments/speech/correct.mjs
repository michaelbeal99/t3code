// Offline replay of the T3 vocabulary pass. References never enter the corrector.
import * as NodeFS from "node:fs";
import { makeSpeechTextCorrector } from "../../apps/server/src/speech/customWords.ts";

const vocabulary = NodeFS.readFileSync(process.argv[2], "utf8").trim().split(/\r?\n/);
const correct = makeSpeechTextCorrector(vocabulary);
for (const line of NodeFS.readFileSync(0, "utf8").trim().split(/\r?\n/)) {
  const row = JSON.parse(line);
  const start = performance.now();
  const text = correct(row.text);
  const correction_ms = performance.now() - start;
  console.log(
    JSON.stringify({ ...row, text, correction_ms, final_ms: row.final_ms + correction_ms }),
  );
}
