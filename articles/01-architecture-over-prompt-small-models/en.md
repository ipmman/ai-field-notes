---
title: "Architecture Over Prompt Engineering: Shipping Structured Output With 4B–9B Models"
date: 2026-12-19
lang: en
tags: [small-llms, structured-output, system-design, prompt-engineering, reliability, local-inference]
summary: "I spent several iterations trying to get MedGemma 4B and Qwen3.5 9B to produce reliable structured output. These notes cover what went wrong, which problems I could fix in code, and where changing the prompt still helped."
author: Joe Yeh
---

# Architecture Over Prompt Engineering: Shipping Structured Output With 4B–9B Models

I was using a 4B model to turn consultation transcripts into SOAP notes.

On one run, the model got to the 12th bullet of the first section and started repeating the same phrase. By the time it hit the token limit, it hadn't written any of the other three sections.

If you're unfamiliar with SOAP, it's a way of organizing clinical notes into four sections:

| Section | What goes in it |
|---|---|
| S — Subjective | Symptoms and experiences reported by the patient |
| O — Objective | What the doctor observes or measures |
| A — Assessment | The doctor's assessment based on the available information |
| P — Plan | Tests, treatment, and follow-up arrangements |

I eventually split the job into four calls, one per section. All four sections appeared this time, but O was copying S, the model was mixing up the speakers, and the plan included medication names that nobody had mentioned.

I spent quite a bit of time rewriting prompts along the way. Looking back, the biggest improvements came from changing what I passed to each call and moving some of the work into the surrounding code.

This post covers that pipeline and a follow-up project where I used Qwen3.5 9B to generate health-report recommendations as JSON.

I'll use “patient” and “doctor” as simplified labels for the two speakers throughout. The conversations, medical findings, and sample model outputs are fictional illustrations of the problems I encountered. The measurements are from the original experiments.

## TL;DR

- I took advantage of the small model's fast inference to split SOAP generation into four calls, aiming to improve output quality while keeping latency acceptable. Each call handled a single section with its own token budget, so a repetition loop in one section could no longer consume the budget for the rest of the note.
- The 4B model kept mixing up speakers even when I labeled every turn in the transcript. Filtering the turns in Python worked much better.
- MedGemma 1.5 4B (F16) captured more genuine observations than 1.0 4B (Q4), but it also included considerably more material that didn't belong in O. I went back to 1.0 at the time.
- A keyword check caught the same speaker-classification error in both MedGemma builds. Maintaining the keyword list became increasingly difficult, and I eventually removed it when I moved to qwen3.8:27b.
- On a separate health-report project, Qwen3.5 9B returned well-formed JSON objects in all 42 calls when I showed it the expected structure. Examples whose content didn't overlap with the report also helped the model match recommendations to the right findings.

## Environment & Setup

| Item | Details |
|---|---|
| Hardware | Apple Silicon Mac mini |
| Operating system | macOS |
| SOAP pipeline timing (§2) | Docker with x86 CPU inference through QEMU emulation |
| MedGemma build comparison (§3) | Native Metal inference on macOS |
| Serving stack | Local inference through Ollama |
| Models used in the main experiments | MedGemma 1.0 4B (Q4), MedGemma 1.5 4B (F16), Qwen3.5 9B (Q4_K_M) |
| Sampling | temperature=0.1 for 4B clinical note generation, temperature=0.15 for Qwen3.5 9B health-report generation |

Clinical notes and health reports were separate tasks. I tuned the temperature for each and kept the setting that worked best in my tests.

## 1. Why rewriting the prompt kept falling short

I initially thought a carefully written prompt would be enough to get usable results from a 4B model. In practice, I kept running into the same kinds of problems.

### When fixing one rule breaks another

I'd seen a similar problem before, while using a 4B model to extract structured findings from a report.

The model followed the required format when it had 2 findings to process. At 3 or more, it started regularly dropping required fields.

I tried moving the rules it tended to miss to the end of the prompt. The missing fields started showing up, but another rule that had moved from the end into the middle started failing instead.

Suppose each finding needs three fields: the finding itself, its location, and its severity.

```
Before reordering: {"finding": "swelling", "location": "left ankle"}
After reordering:  {"finding": "swelling", "severity": "mild"}
Expected:          {"finding": "swelling", "location": "left ankle", "severity": "mild"}
```

The model was originally missing the severity. After I rearranged the rules, it started missing the location.

I started thinking of this as a limited “rule budget” per call. I never measured that limit directly, but it got me wondering whether I could reduce the number of requirements each call had to satisfy.

### The model kept mixing up S and O

Back on the SOAP project, I ran into a similar problem. I'll use the same fictional consultation for the next few examples.

**Illustrative transcript**

```
[patient] I've had a headache for three days, and I've been feeling more tired lately.
[patient] Is this something I should worry about?
[doctor]  Your temperature is normal, and there's no visible swelling.
[doctor]  I wouldn't worry too much about it for now.
[doctor]  Let's go over the test results at your next visit.
```

I wanted the headache and fatigue in S, the temperature and swelling observations in O, and the follow-up arrangements in P.

When generating O, I included the finished S section in the prompt for context and added an explicit instruction:

> Do NOT repeat any fact already in S.

The model copied S into O almost word for word.

```
Completed S: Headache for three days. Increased fatigue.
Generated O: Headache for three days. Increased fatigue.
Expected O: Normal temperature. No visible swelling.
```

I thought explicitly labeling each speaker might help. I tagged every turn in the transcript with [patient] or [doctor] and added the following instruction when generating S:

> For the S section, take ONLY [patient] turns.

The doctor's statements still showed up in S.

```
Generated S: Headache for three days. Fatigue. Normal temperature.
Expected S: Headache for three days. Fatigue.
```

Even with every turn labeled, this 4B model couldn't reliably filter the transcript by speaker.

### Naming a template brought it back

I wanted P to be a flat list of actions. To remind the model what to include, I named four categories in the prompt.

> Write the plan as one bullet per line, covering Diagnostics, Treatment, Monitoring, and Follow-up.

The model turned those categories into headings.

```
- Diagnostics
  - Review the test results.
- Follow-up
  - Schedule a return visit.
```

I removed the category names and left just Write one action per bullet. The output was much closer to what I wanted.

```
- Review the test results.
- Schedule a return visit.
```

In this case, removing the category names worked better than keeping them in the prompt and explicitly asking the model to avoid headings.

## 2. What I tried instead

Initially, I gave the small model the entire transcript and asked it to generate all four sections in a single call, each with its own content and formatting requirements. When problems came up, I mostly tried to improve the output by refining the prompt.

I eventually started considering a different approach. One advantage of using a small model was that inference was fast enough to make several calls while keeping end-to-end latency within an acceptable range. I wanted to see whether I could take advantage of that speed by breaking the original task into smaller, more focused steps to improve overall output quality.

### Generating one SOAP section at a time

The first version (v1) put the full transcript and the formatting instructions for all four sections into a single user message. I used num_predict=1500 and temperature=0.1.

This was the version that produced the repetition loop I mentioned at the beginning.

```
S, bullet 11: Headache for three days.
S, bullet 12: Also reports fatigue, also reports fatigue, also reports fatigue...
[Token limit reached]
O, A, P: Missing
```

Once S got stuck in a loop, the model never had a chance to start the other three sections.

In the second version (v2), I split generation into four calls, each with its own token budget and stop sequence.

Here's the simplified pseudocode:

```
stop = ["\n\n==="]

S = llm.chat(subjective.build(turns),
             num_predict=400, stop=stop)

O = llm.chat(objective.build(turns, S),
             num_predict=300, stop=stop)

A = llm.chat(assessment.build(S, O),
             num_predict=250, stop=stop)

P = llm.chat(plan.build(S, O, A),
             num_predict=300, stop=stop)

return Note(S, O, A, P)
```

Three details mattered here:

- **Each section gets its own token budget.** Even if S gets stuck in another loop, it can only use up its own 400 tokens.
- **Each call has a stop sequence.** Generation stops when the model emits the section delimiter \n\n===. This only helps if the model actually emits it.
- **A and P no longer receive the raw transcript.** A is generated from the completed S and O sections, and P also receives A. This leaves less material for the model to copy directly from the speech-recognition output.

|  | v1: One call | v2: Four calls |
|---|---|---|
| Sections produced | S only, cut off by the loop | All four sections |
| If a section gets stuck in a loop | Can exhaust the entire note's budget | Can only exhaust that section's budget |
| End-to-end wall time | ~12 min | ~13 min (778 s) |

Splitting the calls solved the problem of the last three sections never being generated. Errors in an earlier section could still propagate to the later ones, though.

> **A note on timing**
> These runs used CPU inference inside Docker on a Mac mini, with QEMU emulating x86. Of the 778 seconds recorded for v2, speech recognition took 337 seconds, speaker diarization took 151, SOAP generation took 285, and loading the speech-recognition model took 0.84. The logs didn't account for the remaining few seconds.
> I didn't record individual stage timings for v1, so I can't isolate the latency cost of splitting the LLM calls.

Besides O copying S, A sometimes repeated itself in parentheses, and P occasionally included medication names that nobody had mentioned.

In our fictional consultation, the doctor only said they'd review the test results at the next visit. The model might still produce something like this:

```
A: Headache (patient has a headache).
P: Start medication X and review the results at follow-up.
```

Getting all four sections written still left me with the problem of checking whether the transcript supported what the model wrote.

**Limiting the number of bullets**

I also tried putting an explicit limit on the number of bullets in each section to reduce repetition.

Initially, I'd just asked the model to avoid repeating itself. I changed the S prompt to say At most 10 bullets. and required each bullet to contain one distinct fact. I used the same approach for A and P, with limits of 5 and 6 bullets respectively.

These limits were instructions in the prompt. There was no code truncating the list if the model went over. In my tests, the model followed an explicit numeric limit more reliably, and the lists were less likely to grow out of control.

Looking back, I probably shouldn't have used bullet lists for SOAP notes in the first place. The doctors I was working with routinely wrote related information as short paragraphs, so I eventually switched to that format.

```
Before:
- Headache for three days.
- Increased fatigue.

After:
The patient reports a three-day history of headache
and has been feeling more tired lately.
```

### Filtering speaker turns in code

I initially thought O copying S was a deduplication problem. I compared each bullet in O against the bullets in S using text similarity. If a bullet in O was too similar to one in S, I removed it from O.

**I ended up with an empty O section.**

The doctor's observations had already made their way into S, so the deduplication step removed the very information I wanted to keep.

```
S: Headache for three days. Fatigue. Normal temperature. No visible swelling.
O: Temperature within normal limits. No apparent swelling.

After removing items in O that were similar to S:
O: (empty)
```

I'd also tried labeling the speakers in the transcript and asking the model to filter their statements. As we saw in §1, that didn't work reliably either.

Since every turn already had a role label, I decided to separate the two speakers' turns in Python.

```
patient_turns = [
    t for t in turns
    if role_of(t.speaker) == "patient"
]

doctor_turns = [
    t for t in turns
    if role_of(t.speaker) == "doctor"
]

S = llm.chat(subjective.build(patient_turns))
O = llm.chat(objective.build(doctor_turns, S))
```

When generating S, the model never sees the doctor's turns. When generating O, it receives the doctor's turns along with the completed S section.

For our example, that gives us:

```
S: Headache for three days. Increased fatigue.
O: Normal temperature. No visible swelling.
```

Whenever I can select the relevant input with a list comprehension, a SQL WHERE clause, or a lookup, I now do that before calling the model.

**When deduplication actually helped**

On another occasion, the model repeated exactly the same bullet four times within O.

```
Before: Normal temperature. Normal temperature. Normal temperature. Normal temperature.
After: Normal temperature.
```

Five lines of Python were enough to fix this one. I compared the strings directly and kept the first occurrence of each.

Removing identical lines within O preserved the original observation. Removing similar lines across S and O had deleted it.

**Knowing who said something only gets you so far**

During a consultation, the doctor describes examination findings, reassures the patient, explains their condition, and discusses what to do next. All of that comes from the same speaker.

The same applies to the patient. For this particular application, I wanted S to capture the reported symptoms, but the model sometimes included the patient's questions as well.

```
S: Headache for three days. Fatigue. Patient asks whether it's serious.
O: Normal temperature. No visible swelling. Return for follow-up.
```

The question about whether the condition was serious fell outside what I wanted to extract for S. The follow-up arrangement belonged in P.

I continued to run into both problems.

**Filtering the input made O hit its token limit**

At this stage, the model returned O as JSON for the application to process.

After I filtered the input by speaker, O became considerably longer and started hitting its original 300-token limit. Generation stopped before the model had finished writing the JSON, so the response failed validation.

Here's an abbreviated example:

```
300 tokens: {"observations": ["Normal temperature", "No visible...
500 tokens: {"observations": ["Normal temperature", "No visible swelling"]}
```

Increasing num_predict for O from 300 to 500 resolved the truncation in this setup.

### Checking the model's speaker choice against role-specific phrases

There's one detail I skipped in the previous example: how does role_of() know which speaker is the doctor?

Speaker diarization gave me labels like SPEAKER_01 and SPEAKER_02, but it didn't tell me what role either person had.

I gave that job to the LLM. On one recording, it picked a speaker whose entire contribution was a one-line greeting. It even wrote a detailed explanation describing examinations and measurements that speaker had never performed.

**Illustrative example**

```
SPEAKER_01: Good morning.
SPEAKER_02: Let me take your temperature and check your blood pressure.

LLM prediction: SPEAKER_01 is the doctor.
LLM explanation: SPEAKER_01 measured the patient's temperature and blood pressure.
```

I revised the prompt and asked the model to try again. It picked the same speaker and came up with an even more elaborate explanation.

Since the explanation didn't match the transcript, I wondered whether I could use the transcript itself to check how plausible the model's choice was.

I put together a list of 12 phrases commonly used by doctors during examinations and measurements, then added a check after the LLM's classification step.

```
# Simplified pseudocode
def classify_doctor(turns):
    pick = llm_classify(turns)

    # Keep the original choice if the speaker used a marker phrase
    if marker_hits(turns_of(pick)) > 0:
        return pick

    # Otherwise, compare marker counts across speakers
    hits = {
        spk: marker_hits(turns_of(spk))
        for spk in speakers(turns)
    }

    best = max(hits, key=hits.get)

    if hits[best] > 0:
        warn(f"LLM picked {pick}, markers point to {best}")
        return best

    # No supporting evidence, so keep the original choice and log a warning
    warn("No speaker matched any marker")
    return pick
```

On the test recording, the doctor's turns matched 6 of the 12 phrases. The other speaker matched none. That was enough for the code to correct the LLM's prediction.

The same check later caught the same mistake when I tried a different MedGemma build.

|  | Second LLM call | Keyword check |
|---|---|---|
| Result on this recording | Picked the same wrong speaker | Corrected the original prediction |
| Added latency | ~3–5 seconds | Less than 1 ms in plain Python |
| If neither speaker matches a keyword | Returns the model's prediction | Keeps the original prediction and logs a warning |

There was an obvious limitation. As long as the speaker the LLM picked had used at least one of the phrases, the code accepted that choice without checking how many matches the other speaker had.

In practice, patients often used those same phrases, so the check didn't always catch it when the model picked the wrong speaker. That was one of the reasons I eventually removed the rules.

### Getting structured JSON out of Qwen3.5 9B

On a separate project, I used Qwen3.5 9B to generate recommendations based on findings in health reports.

The pipeline had 7 steps. Each step made one call to the model and expected a JSON object in return. If a response came back in the wrong format, the code processing that step couldn't read it properly.

I first tried enforcing the output format through Ollama's API.

Ollama's format parameter lets you specify the structure of the response. If you're using Pydantic, you can pass the JSON Schema generated by your model directly.

```
response = ollama.chat(
    model="qwen3.5:9b",
    messages=messages,
    format=MySchema.model_json_schema(),
)
```

On Ollama 0.24.0, I tried passing a JSON Schema through format without mentioning JSON in the prompt. qwen3.5:9b (Q4_K_M) returned plain text.

```
Expected: {"items": ["Review the test results"]}
Received: Review the test results.
```

I only tested one prompt this way. For the subsequent runs, I showed the expected JSON structure directly in the prompt.

The same format constraint worked with Gemma 3. In a later test on Ollama 0.33.3, it also worked with qwen3.8 when I disabled thinking. I wouldn't generalize the earlier result to Qwen3.5 as a whole.

**Showing the JSON structure instead of describing it**

I tried a few different ways of specifying the output format to see how the model interpreted them.

For example, suppose I wanted a field called items containing a list of strings.

| Prompt instruction | What the model did |
|---|---|
| Return JSON with field items: a list of strings | Often returned just ["...", "..."], leaving out the {"items": …} wrapper |
| … with field intro | Treated the word field as part of the key and returned {"field_intro": "..."} |
| Return JSON shaped exactly like {"items": ["...", "..."]} | Returned a JSON object with the structure shown in the prompt |

The first two responses could both be perfectly valid JSON. They just didn't have the structure the application expected.

I included an example of the expected JSON structure in the prompt for each step, then ran the entire pipeline 6 times on the same test input.

With 7 calls per run, that gave me 42 responses to check.

**All 42 responses were well-formed JSON objects.**

A response can still be missing required fields, contain values of the wrong type, or simply get the content wrong.

The next thing I wanted to check was whether the recommendations made sense.

**Using examples that don't overlap with the report**

In one of the steps, the model had to generate recommendations based on the findings in the report and explain the reason for each one.

Sometimes it would pull several unrelated findings into the explanation for a single recommendation. In one case, it even recommended the opposite of what the finding called for.

Here's an illustration using a fictional blood-test report.

```
Findings: Elevated cholesterol. Low vitamin D.

Bad: Review cholesterol because cholesterol is elevated and vitamin D is low.

Expected: Review cholesterol because cholesterol is elevated.
          Review vitamin D because vitamin D is low.
```

I wanted each recommendation to clearly identify the finding it addressed, so I added the following instruction to the prompt:

> Base each recommendation on the single finding it directly addresses, and cite only that finding as its reason.

This helped, but the model still mixed up findings occasionally. I decided to add a couple of examples to show it how I wanted the recommendations written.

An earlier experiment had made me cautious about what to put in those examples. I'd used examples from the same domain as the input, and the model had copied details from them into the report as if they were actual findings.

```
Prompt example: Elevated cholesterol → Review cholesterol.
Actual input: Low vitamin D.
Generated output: Review vitamin D and elevated cholesterol.
```

The report now contained an abnormal cholesterol finding that had never appeared in the input.

This time, I kept the instruction and added two example lines whose content didn't overlap with the actual input. I also explicitly told the model to follow only the structure of the examples.

For instance, if I were working with routine blood-test results, I could use examples from dentistry.

**Illustrative dental example**

```
Chipped tooth → Have the tooth examined because part of it has chipped.
Loose filling → Have the filling checked because it has come loose.
```

Each recommendation refers to exactly one finding. The model can follow that pattern, and the details about teeth and fillings have little in common with the blood-test results it's processing.

I tested the following versions of the prompt to see how often the model included unrelated findings in its explanations.

| What I put in the prompt | How often the model mixed up findings |
|---|---|
| No instructions about which findings to cite | 4 out of 6 runs |
| Asked the model to cite only the finding each recommendation addressed | About 1 in 3 runs |
| Kept that instruction and added examples with non-overlapping content | 0 out of 3 runs |

With the examples in place, the recommendations covered every finding in all 3 runs. None of the example content appeared in the output.

**What happened when I added a third example**

The recommendations matched the findings more consistently, but the outputs from all 3 runs were almost identical word for word. Each recommendation had also become shorter.

I wondered whether another example would help bring back some of the detail, so I increased the number of example lines from two to three.

The model copied the phrasing of the first example and stopped after a single recommendation.

Using our fictional blood-test report again:

```
Input: Elevated cholesterol. Low vitamin D.
Expected: ["Review cholesterol", "Review vitamin D"]
Received: ["Review cholesterol"]
```

The resulting array contained just one element and failed the schema validation I had in place. Retrying with the same settings produced byte-identical output.

I compared the two-line and three-line versions in a separate set of runs.

| Example lines | Schema validation failures |
|---|---|
| 2 | 0 out of 4 runs |
| 3 | 2 out of 5 runs |

I ended up going back to two lines.

I only ran each version of the prompt 3–6 times in these experiments. The results were enough to help me decide which version to keep, but I wouldn't read too much into the exact percentages.

## 3. Comparing two MedGemma builds on the same pipeline

Back on the SOAP project, there were two problems I particularly wanted to solve.

The doctor's instructions sometimes ended up in O, and the speaker classifier still needed the keyword fallback.

I wanted to see whether a newer MedGemma build would handle either problem better.

I ran MedGemma 1.0 4B and 1.5 4B on the same recording, using the same pipeline and the Mac's Metal backend.

MedGemma 1.0 was quantized to Q4, while 1.5 ran at F16. Since both the model version and the numerical precision changed, I couldn't isolate the effect of the version upgrade. What I wanted to know at the time was which of the two available builds would work better for this system.

I also found later that the same model could produce different content depending on whether I ran it on Metal or under CPU emulation. The results below are from the Metal setup, and the timings aren't directly comparable with the CPU-emulated runs in §2.

|  | 1.0 4B (Q4) | 1.5 4B (F16) |
|---|---|---|
| End-to-end wall time | 118 s | 151 s (+28%) |
| Speaker classification | ~5 s | 17.79 s (3.5×) |
| Total note generation time | 14 s | 35 s (2.5×) |
| Speaker classification result | Incorrect, corrected by keyword check | Incorrect, corrected by keyword check |
| S phrasing | Close to a verbatim quote | Condensed clinical note |
| Genuine observations captured in O | 3 | 5 |
| Out-of-scope items in O | 3 | ~12 |
| Total bullets in O | 7 | 29 |
| P specificity | Concrete medication guidance | More general wording |

**What did the differences look like?**

Using the fictional consultation from earlier, here's an illustration of the difference in how the two builds wrote S.

```
Verbatim: “I've had a headache for three days, and I've been feeling more tired lately.”
Condensed: The patient reports a three-day history of headache and increased fatigue.
```

Doctors routinely summarize the patient's account in short, coherent paragraphs when writing SOAP notes. The 1.5 build came closer to that clinical documentation style.

The difference in O was a little more complicated.

```
Shorter version:
- Normal temperature.

More detailed version:
- Normal temperature.
- No visible swelling.
- No need to worry for now.
- Review the test results at the next visit.
```

The second version captured an additional observation, but it also included the doctor's reassurance and follow-up instructions.

In the actual comparison, the number of bullets in O went from 7 to 29 with the 1.5 build. It captured 2 more genuine observations, going from 3 to 5. But the number of out-of-scope items, including instructions, explanations, and reassurances, also went from 3 to about 12. I didn't categorize the remaining bullets at the time.

P showed a different trade-off. The 1.0 build tended to retain more specific details about the plan, while 1.5 sometimes summarized them in broader terms.

```
More specific: Review the test results at the next visit.
More general: Continue monitoring and reassess.
```

As for speaker classification, both builds picked the same wrong speaker. The 1.5 build came up with an even more detailed explanation for its mistake.

This comparison used a single recording. Although 1.5's summaries in S were closer to how doctors routinely write SOAP notes, the extra material in O meant more cleanup, and the speaker classifier still made the same mistake. I went back to 1.0 at the time.

**What happened to the keyword check?**

The keyword check was cheap to run, but maintaining it took more work than I expected.

Every time a new recording broke the existing rules, I had to go back and adjust them. A bigger problem was that patients also used many of the same terms as doctors.

```
[doctor]  Let me check your blood pressure.
[patient] I checked my blood pressure at home yesterday.
```

If “blood pressure” is one of the phrases I'm using to identify the doctor, both speakers match. If the model picked the wrong speaker in the first place, the check wouldn't catch it.

Given the hardware I had at the time, it was a practical workaround. Once I had the hardware to run qwen3.8:27b, I found it was much better at identifying speaker roles than the 4B models and rarely got them wrong. I no longer needed the fallback, so I removed the keyword table entirely.

Here's a summary of the problems I ran into and what I ended up changing.

| What went wrong | First attempt | What I changed |
|---|---|---|
| Fixing one formatting rule broke another | Reordered the rules | Reduced the number of requirements per call |
| S used up the entire note's token budget | Generated all four sections together | Gave each section its own call and token budget |
| O copied S | Removed similar text from O and added speaker tags | Filtered transcript turns by speaker before generation |
| O contained identical repeated bullets | — | Removed exact duplicates within O |
| O was truncated after filtering | Kept the original token budget | Raised the limit from 300 to 500 |
| The model picked the wrong speaker as the doctor | Retried with a stronger prompt | Added a temporary keyword check and removed it after moving to qwen3.8:27b |
| The plan contained nested headings | Asked for one bullet per line | Removed the category names from the prompt |
| JSON keys or the outer structure were wrong | Described the fields in words | Showed the expected JSON structure |
| Recommendations cited unrelated findings | Added an explicit instruction | Added examples whose content didn't overlap with the input |
| A third example caused validation failures | Retried the same prompt | Went back to two example lines |
| The newer MedGemma build included more irrelevant content | Tested 1.5 on the same recording | Returned to 1.0 at the time |

## Limitations and open questions

- **What belongs in each section?** Filtering by speaker helped, but the doctor's instructions sometimes still ended up in O, and patient questions or expressions of concern occasionally appeared in S.
- **Would the same changes work on different inputs?** Most of these experiments involved testing different configurations against the same recording or report. I'd want to try a wider range of inputs before applying these approaches elsewhere.
- **How much of this is still necessary with larger models?** I eventually moved to a 27B model, but I haven't systematically compared these approaches across model sizes.
- **How far should I take sectioning?** Four calls worked better than one for the SOAP pipeline. If I kept splitting the task into smaller pieces, at what point would the extra latency and token cost outweigh the benefits? I haven't tested that yet.


