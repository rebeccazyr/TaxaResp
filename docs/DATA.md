# Data Sources and Packaged Splits

## Packaged task splits

The repository includes the six task-level JSONL files used by the paper:

| File | Tasks | Role |
| --- | ---: | --- |
| `data/dblp/train_2018_3000.jsonl` | 3,000 | DBLP training |
| `data/dblp/valid_2018_500.jsonl` | 500 | DBLP checkpoint and threshold selection |
| `data/dblp/test_2019_500.jsonl` | 500 | DBLP formal test |
| `data/uspto/train_2018_3000.jsonl` | 3,000 | USPTO training |
| `data/uspto/valid_2018_500.jsonl` | 500 | USPTO checkpoint and threshold selection |
| `data/uspto/test_2019_500.jsonl` | 500 | USPTO formal test |

The paired ID tables and build manifests are retained where available. The USPTO directory also includes its temporal validation and abstract-coverage reports.

## DBLP source

The raw local input was AMiner DBLP+Citation V12 JSON rather than the current dblp.org XML dump. V12 supplies paper and author IDs, citations, Fields of Study, and FoS weights required by this pipeline.

- AMiner V12 documentation: https://www.aminer.cn/aboutus/en-US/articles/655db2202ab17a072284bc0c
- OpeNTF upstream benchmark: https://github.com/fani-lab/OpeNTF
- Expected external path: `data/raw/dblp.v12.json`

The raw file is approximately 12GB and is excluded from Git. Record its exact download snapshot and SHA-256 before a public archival release.

## USPTO source

The pipeline uses PatentsView patent, inventor, CPC, abstract, and citation tables. The fixed 2024 metadata snapshot is available from Zenodo:

- Fixed snapshot: https://zenodo.org/records/15783125
- Current USPTO PatentsView portal: https://www.uspto.gov/ip-policy/economic-research/patentsview-data
- CPC resources: https://www.uspto.gov/patents/search/classification-standards-and-development
- Expected external directory: `data/raw/uspt/`

The full source tables occupy approximately 9.2GB, excluding the additional 2024 abstract and citation files.

## Large generated artifacts

Full training requires generated role descriptions and aligned embedding matrices that are not tracked here:

- GPT-5-mini or GPT-OSS-20B task-node role descriptions.
- OpenAI `text-embedding-3-small` or multilingual E5 role vectors.
- Time-filtered expert-history text and embeddings.
- Citation graphs and Louvain memberships used for training and soft matching.
- Assignment-aware teacher edge labels.

Each embedding matrix must be stored with its ID table, model name, vector dimension, dtype, normalization setting, and checksum. GitHub Releases, an institutional repository, or object storage is more suitable than ordinary Git for these files.

## Temporal safeguards

- 2018 train and validation tasks use histories and citations strictly before 2018.
- 2019 tests use histories and citations strictly before 2019.
- Embed-Soft thresholds are frozen on validation: 0.3065 for DBLP and 0.2989 for USPTO.
- CiteGraph Louvain resolution is frozen at 1.5 for both datasets.

