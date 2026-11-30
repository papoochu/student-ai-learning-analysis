# How University Students Use Generative AI to Support Learning

**EE400/EE598 NLP research project** · [Analysis notebooks](notebooks/) · [Selected results](results/)

## Overview

This project investigates how university students use generative AI for academic help and how well natural-language-processing methods can characterize their requests. It combines **unsupervised topic modeling**, **zero-shot educational-assistance classification**, and exploratory **conversation-level analysis** on the StudyChat dataset.

The project asks two research questions:

1. **What themes and patterns emerge in university students' use of generative AI to support learning?**
2. **How accurately can zero-shot models classify the type of educational assistance requested, compared with human-coded reference labels?**

Topic models describe **what students discuss**; assistance categories describe **what they ask the AI to do**. Neither alone establishes learning outcomes or the depth of students' engagement.

## Dataset

The study uses [StudyChat](https://huggingface.co/datasets/wmcnicho/StudyChat), a **gated** collection of university student–AI interactions. Access requires approval and Hugging Face authentication.

| Dataset characteristic | Count |
| --- | ---: |
| Original interactions | 16,851 |
| Cleaned prompts used for modeling | 16,597 |
| Students | 203 |
| Conversations remaining after cleaning | 2,186 |
| Unique cleaned prompt texts | 15,363 |

Cleaning removed one blank prompt and 253 prompts exceeding 1,000 whitespace-separated words. Exact repeated prompts were **retained** for interaction-level analysis because repetition may be meaningful; deduplication was examined separately. Each cleaned student prompt is treated as one document for prompt-level models.

> **Data access and privacy:** The underlying dataset is gated. This repository is intended to document analysis code, aggregate findings, and coding methodology—not to redistribute the full gated corpus. Obtain access through the dataset provider. Avoid committing additional raw conversations, user identifiers, or complete prompt-level exports without confirming the applicable sharing permissions. Some existing annotation files contain prompt excerpts or text; review them before reusing or distributing.

## Methods and main findings

### Topic modeling

Several complementary methods were explored on cleaned student prompts.

| Method | Selected configuration | Key observation |
| --- | --- | --- |
| **K-means** | 31 clusters in the exploratory comparison | Recurring code and coursework vocabulary strongly shaped clusters; deduplication changed the identity of some clusters. |
| **LDA** | **11 topics**; UMass coherence **−1.8269**; training perplexity **514.42** | Technical themes such as language modeling, regression, search trees, and neural-network implementation appeared, although some topics were mixed. |
| **NMF** | **5 topics**; UMass coherence **−0.9980**; reconstruction error **123.32** | Broad language patterns included autocomplete/trees, model training, frequency tables, SQL queries, and dataset preprocessing. |
| **LSA / Truncated SVD** | **3 components** in the tested 1–15 component scan | Signed term contrasts reflected recurring assignment language; the three components explained about **3.08%** of TF-IDF variance. |
| **BERTopic** | **119 discovered topics** in the full-corpus experiment | More granular semantic topics, with roughly **22%** of prompts treated as outliers. |

The LDA and NMF configurations were selected from **tested candidate counts**, balancing quantitative topic-quality metrics with inspection of top terms and representative prompts. Their topic words are descriptions of co-occurring language, **not** direct evidence of learning strategies.

### Zero-shot assistance classification

A single human annotator reviewed **200 prompts**, sampled at one prompt per student where possible, to provide eight reference labels:

- **Concept Explanation**
- **Debugging**
- **Code Generation**
- **Code Explanation / Review**
- **Problem Solving**
- **Data Processing**
- **Assignment Guidance**
- **Other / Unclear**

The label definitions and coding rules are available in [the codebook](results/studychat_assistance_codebook_final.csv) and [coding rules](results/studychat_coding_rules_final.csv). The [reviewed annotation sample](results/studychat_annotation_200_reviewed.csv) is also in the repository; use it in accordance with the dataset's restrictions.

Experiments explored BART-MNLI category prompts, Sentence-BERT description similarity, and an instruction-following zero-shot configuration with **Qwen2.5-3B-Instruct**. Additional rule-assisted and few-shot variations were exploratory and are **not** the final zero-shot method.

**Selected zero-shot configuration:** Qwen2.5-3B-Instruct, four-bit quantization, explicit category instructions, deterministic generation, and head-and-tail compression for long prompts (first 300 and last 300 characters when exceeding 700 characters).

| Evaluation metric | Held-out set (100 prompts) |
| --- | ---: |
| Accuracy | **45.0%** |
| Macro F1 | **0.4369** |
| Invalid outputs | **0** |

This reserved evaluation split was drawn from the reviewed 200 prompts; earlier exploration had already examined aggregate results for the complete sample, so it is not a wholly independent external validation set. Class-level performance varied considerably: **Problem Solving recall was 0%**, and **Data Processing recall was 13%**. Reported corpus-wide label distributions must therefore be read as **model predictions, not verified proportions of student behavior**.

The selected configuration was applied to **all 16,597 cleaned interactions**, using a cache for **15,363 unique prompt texts** and checkpointed inference. The complete output included **57 invalid predictions**.

| Model-predicted assistance type | Interactions |
| --- | ---: |
| Concept Explanation | 6,089 |
| Other / Unclear | 3,510 |
| Code Generation | 2,149 |
| Debugging | 1,953 |
| Code Explanation / Review | 1,889 |
| Assignment Guidance | 470 |
| Data Processing | 343 |
| Problem Solving | 137 |
| Invalid output | 57 |

### Repeated prompts and conversation context

Exact-duplicate analysis identified **455 repeated prompt texts**, of which **369** occurred across multiple students. Code Generation accounted for **434 of the 1,234 additional occurrences** of duplicated prompts (35.2%), despite comprising 11.2% of unique prompt texts according to the selected classifier.

Conversations containing a prompt shared across students were longer on average (**14.49** vs. **5.09** cleaned interactions). **This is an association, not evidence of causality:** longer conversations offer more opportunities to contain a repeated prompt.

Examples of common code or assignment instructions appearing in different conversations suggest that **shared coursework can create strong textual similarity even when students' surrounding questions differ**. Repetition alone does not establish whether a student sought passive review, a direct answer, or an iterative exchange.

A separate *Three Paths* framework—**Passive Review**, **Direct Question**, and **Strategic Dialogue**—is intended for **conversation-level** interpretation. These paths should not be inferred directly from individual prompt labels or conversation length, and their corpus-wide prevalence has not been systematically estimated here.

## Repository structure

```text
student-ai-learning-analysis/
├── notebooks/
│   ├── dataset_exploration.ipynb
│   ├── k_means.ipynb
│   ├── lda_nmf.ipynb
│   ├── lsa.ipynb
│   ├── bertopic_analysis.ipynb
│   ├── human_coding_analysis.ipynb
│   └── zero_shot_classification.ipynb
├── results/
│   ├── bertopic_saturation_results.csv
│   ├── studychat_annotation_200_reviewed.csv
│   ├── studychat_assistance_codebook_final.csv
│   └── studychat_coding_rules_final.csv
├── studychat_embeddings.npy
└── README.md
```

The full classified corpus and detailed checkpoints were generated separately and are **not assumed to be publicly available in this repository**.

## Reproducing the analysis

1. Request access to [StudyChat on Hugging Face](https://huggingface.co/datasets/wmcnicho/StudyChat) and authenticate with a token authorized for the dataset.
2. Open the notebooks in [Google Colab](https://colab.research.google.com/) or a suitable Jupyter environment. Install each notebook's dependencies as indicated by its import/setup cells.
3. Begin with [dataset exploration](notebooks/dataset_exploration.ipynb), then run the relevant topic-modeling notebooks: [K-means](notebooks/k_means.ipynb), [LDA/NMF](notebooks/lda_nmf.ipynb), [LSA](notebooks/lsa.ipynb), and [BERTopic](notebooks/bertopic_analysis.ipynb).
4. Consult the [human coding](notebooks/human_coding_analysis.ipynb) and [zero-shot classification](notebooks/zero_shot_classification.ipynb) notebooks for reference-label evaluation and model experiments.
5. For long full-corpus inference runs, retain checkpoint files in private persistent storage. The exact checkpoint/Drive location is specific to the original analysis environment and may need adjustment.

Example dataset access after approval:

```python
from huggingface_hub import notebook_login
import pandas as pd

notebook_login()
df = pd.read_json(
    "hf://datasets/wmcnicho/StudyChat/data.jsonl",
    lines=True
)
```

These are research notebooks, not a packaged command-line tool. Some notebooks depend on runtime-specific setup or saved artifacts; reproducing every figure may require following their cells in order.

## Limitations

- Only **one human annotator** established the reviewed reference labels; no inter-annotator agreement is reported.
- The 200-prompt reference set is **student-balanced**, not a random representative sample of all interactions.
- **45% held-out accuracy** is insufficient to treat full-corpus category counts as ground truth.
- Very short requests and prompts containing extensive code, tables, or assignment text can be ambiguous without conversation context.
- Duplicate wording can reflect shared assignments, copied material, or repeated requests; it does **not** establish student intent or learning outcomes.
- Topic coherence, topic separation, and reconstruction error evaluate different model characteristics; their numerical values should not be directly compared across modeling families as if they were a single common score.

## Project context

Developed for **EE400/EE598**, investigating educational uses of generative AI through exploratory NLP methods and evaluated zero-shot classification.

**Dataset:** [StudyChat — wmcnicho/StudyChat](https://huggingface.co/datasets/wmcnicho/StudyChat). Please consult the dataset's own documentation for authorship, citation instructions, access terms, and permitted uses.
