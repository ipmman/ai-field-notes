# ai-field-notes

A collection of practical AI engineering notes from experiments I've run and systems I've built. I write about what went wrong, what I tried, and the trade-offs behind the decisions I made.

These notes are for engineers working on their own experiments, whether they're reading the articles themselves or working with AI agents. You can point your agent to a relevant article when debugging a problem, evaluating an approach, or deciding what to try next.

The focus is on sharing practical engineering experience. This repository does not include runnable implementations or benchmark reproduction scripts.

- Each article is written in English and includes a Traditional Chinese (繁體中文) translation.
- All articles are written in plain Markdown. The [`llms.txt`](llms.txt) file at the repository root helps AI agents find and reference relevant articles.

## Articles

| Date | Article | English | 繁體中文 | Topics |
|---|---|---|---|---|
| 2026-12-19 | Architecture Over Prompt Engineering: Shipping Structured Output With 4B–9B Models | [en](articles/01-architecture-over-prompt-small-models/en.md) | [zh-TW](articles/01-architecture-over-prompt-small-models/zh-tw.md) | small LLMs, structured output, system design |

## Layout

```
ai-field-notes/
├── README.md                  # index for human readers (start here)
├── llms.txt                   # machine-readable index for AI agents
└── articles/
    └── 01-architecture-over-prompt-small-models/
        ├── en.md              # English (original)
        └── zh-tw.md           # Traditional Chinese (translation)
```

Conventions:

- Folder names start with a two-digit sequence number followed by a short English slug.
- Each article begins with YAML front matter containing `title`, `date`, `lang`, `author`, `tags`, and `summary`. Translations also include `translation_of`.
- Each article opens with a **TL;DR** and uses descriptive `##` and `###` headings so any section can be read and cited on its own.
- Code samples are sanitized pseudocode. Identifying details from employers or clients are removed or generalized.

## About

I'm Joe Yeh, an AI engineer focused on computer vision and NLP, with hands-on experience building multimodal RAG systems. I still remember when attention mechanisms were being paired with LSTMs and Transformers were just emerging. It's been a joy to watch the field evolve and to grow alongside it.

## License

All content in this repository is licensed under [CC BY-NC-SA 4.0](LICENSE) (Attribution-NonCommercial-ShareAlike 4.0 International).

You're welcome to apply the ideas, methods, and findings from these notes in your own research or commercial products. Please ask for permission before reusing the articles or figures for commercial purposes, such as in paid courses, subscription newsletters, or paid ebooks.
