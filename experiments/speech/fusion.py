"""Conservative offline replacement of one time-aligned multiword span."""
import json
import sys



def fuse(row):
    base = row["glossary"]
    hits = row["triggers"]
    data = row["timeline"]
    if len(hits) != 1 or base != row["raw"] or not data:
        return base
    hit = hits[0]
    form = hit["form"].split()
    if hit["confidence"] < .95 or len(form) < 2:
        return base
    tokens = [r["word"] for r in data]
    if tokens != base.split():
        return base
    spans = []
    for i in range(len(data)-len(form)+1):
        j = i + len(form)
        if (abs(data[i]["start"]*1000-hit["onset_ms"]) <= 100 and
                abs(data[j-1]["end"]*1000-hit["end_ms"]) <= 100 and
                sum(x == y for x, y in zip(form, tokens[i:j])) >= len(form)-1):
            spans.append((i, j))
    if len(spans) != 1:
        return base
    i, j = spans[0]
    return " ".join(tokens[:i] + [hit["term"]] + tokens[j:])


if __name__ == "__main__":
    for line in sys.stdin:
        row = json.loads(line)
        print(json.dumps(dict(row, fused=fuse(row))))
