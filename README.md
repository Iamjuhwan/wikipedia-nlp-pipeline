# Wikipedia NLP Pipeline — GSoC 2026 Warm-up

Streaming pipeline for Spanish Wikipedia dumps.
Produces clean text, NE links, token frequencies, and neologism detection.

## Usage
```bash
pip install wikitextparser tqdm
python step2_pipeline.py --dump-old <path> --dump-new <path> --output-dir ./output
```

