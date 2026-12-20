import hashlib
import json
import sys
import wave
from pathlib import Path
from stream import synthesize

cases = [
    ("Please type script headings in blue.", None),
    ("The spider spun a web near the socket.", None),
    ("Get the lab ready for class.", None),
    ("Please get hub access tomorrow.", None),
    ("The dock worker moved the boxes.", None),
    ("Check the pull request in git hub.", "GitHub"),
    ("The team uses type script.", "TypeScript"),
    ("The web socket is closed.", "WebSocket"),
]
directory = Path(sys.argv[1])
directory.mkdir()
with (directory / "refs.jsonl").open("w") as refs:
    for i, (sentence, term) in enumerate(cases):
        path = directory / f"{i}.wav"
        with wave.open(str(path), "wb") as out:
            out.setparams((1,2,16000,0,"NONE",""))
            out.writeframes(synthesize(sentence))
        intended = sentence
        if term:
            intended = sentence.replace({"GitHub":"git hub","TypeScript":"type script",
                                         "WebSocket":"web socket"}[term],term)
        print(json.dumps(dict(audio_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              intended=intended, identifiers=[term] if term else [])),file=refs)
