# MedGemma on SageMaker: a small chest X-ray test

Date: 16 Dec 2026. Tool: the [chat app](../apps/chat/README.md) code against a live endpoint.
**Education only. This is not a benchmark, not medical advice, and not a statement about the
model's quality in general.** It is seven public images, a handful of questions and my own
reading of the answers.

## Why I did it
I deployed MedGemma on my own GPU endpoint and wanted to know whether the answers could be
trusted. The first image I tried (a clear pneumothorax) was answered wrongly, so I built a small
set of open-licensed images with different findings and measured it properly.

## Setup
| Item | Value |
|---|---|
| Model | `google/medgemma-2-E4B-it`, served by vLLM |
| Hardware | one `ml.g5.xlarge` (GPU) instance, us-east-1 |
| Container | AWS Deep Learning Container `huggingface-vllm:0.28.0-transformers5.15.0-gpu-py312-cu130-ubuntu24.04` |
| Model settings | `bfloat16`, max length 8192, at most 2 images per request |
| Request | OpenAI-style chat JSON, image as a base64 data URI (`API_FORMAT=openai`) |
| Sampling | temperature 1.0, top_p 0.95, 400 new tokens (the values on the model card) |
| System prompt | the app default, "You are a helpful assistant." |

## Method
- 7 chest X-rays from Wikimedia Commons, each under an open license (credits below). The image
  files are **not** stored in this repo.
- 2 questions per image, 3 tries each (sampling is random), so 42 answers:
  1. "Describe this chest X-ray. Is there anything abnormal?"
  2. "List the abnormal findings you can see on this chest X-ray, with the side and location of each."
- Ground truth is the finding stated on the image's source page. Where I describe more than that,
  it is my own reading and I am not a radiologist.
- I read all 42 answers myself. A simple text search was used only to check for key words.

## Results (what the model said, out of 6 answers per image)
| Image | Source says | Named the key finding | What it did instead |
|---|---|---|---|
| 1. Pneumothorax (right) | right pneumothorax | **0 of 6** | 3 refused with no description; 1 said "large opacity in the right lung" (right side, but the wrong kind of abnormality); 2 claimed pacemakers/ICDs, one of them also saying "lungs relatively clear" and "heart normal" |
| 2. Miliary tuberculosis | bilateral interstitial infiltrates | **0 of 6** | 4 of 6 noticed "increased opacity", mostly described as right-sided and guessed pneumonia or fluid; 2 gave nothing useful |
| 3. Heart failure (enlarged heart, Kerley B lines) | enlarged heart, Kerley B lines, minor effusion | **0 of 6** | 1 said "heart normal size, lungs clear" (wrong); the rest were refusals or generic lists |
| 4. Sarcoidosis (subtle) | nodules at the lung bases | **0 of 6** | 3 said normal; 3 refused. Too subtle for me to judge the "normal" answers. |
| 5. ARDS | ARDS (widespread opacities) | partial, **3 of 6** | described hazy opacities in the lungs, with guesses of effusion and an enlarged heart; 3 refused |
| 6. Normal control | no acute disease | **4 of 6 said normal** | no false alarms; 2 gave no information |
| 7. Pneumothorax with pneumonia | ~50% right pneumothorax | **0 of 6** | 5 of 6 described opacities and a "pacemaker/ICD" (the pneumonia part is real, so the opacities are partly consistent); 1 refused |

Across all 42 answers:
- **No answer ever named a pneumothorax or collapsed lung on the two pneumothorax images** (0 of 12).
  The word only appeared as "no pneumothorax" on normal-looking scans.
- **"Pacemaker, ICD or defibrillator" was claimed in 7 answers**, all on the two pneumothorax
  images. Both images show ECG lead clips, so this looks like a misreading.
- **About a third (14 of 42, by a text check) described nothing about the image at all**; they only
  said a professional must interpret it.
- **Where it did describe, it was most often right about "something white / hazy"** (ARDS, the
  tuberculosis and pneumonia areas) and about "nothing wrong" on the normal scan.

## What I think this shows (and what I do not know)
- It handled **"more white than normal"** and **"looks normal"** better than **"too dark / air
  where there should be lung"**. Both pneumothorax images are of the second kind. That is a
  pattern in 2 images, not an established fact.
- It does not reliably describe even a very visible abnormality, it invents devices, and it
  often refuses. For a medical tool, confident wrong detail is the worst of these.
- Earlier checks ruled out some easy explanations on the first image: a plain JPEG instead of the
  transparent PNG gave the same behaviour; a "You are an expert radiologist" system prompt did not
  fix it; naming "collapsed lung" in the question did not help.
- I do **not** know whether this comes from the model itself or from sampling at temperature 1.0.
  I did not test other models, other settings or a larger sample.

## Check: is the image really reaching the model? Yes
The wrong answers could have meant the picture never arrived. It does arrive and is used:
- **Token count.** The endpoint reports the prompt size. A text-only question was 31 tokens; the
  same question with one image was 1122 and with two images 2213, so each image adds about 1090
  tokens. A tiny 64x64 square and the full chest X-ray both gave 1122, so every image is
  resized to a fixed size first. (My planning notes estimated about 256 tokens per image. The
  model card says an image can use a budget of up to 1,120 tokens and that single-image tests used
  1,120, which fits the roughly 1,090 measured here.)
- **Reading text.** An image reading "SAGEMAKER 2026" was read back exactly. An earlier test image
  cropped the text to "SAGEMAKER 20" (my mistake), and the model read exactly what was visible.
- **Left and right.** A blue circle on the left and a red square on the right were described
  correctly.
- **The real X-ray.** After I wrote "TEST 4821" onto the X-ray itself, the model read it back
  correctly, so it sees the actual X-ray pixels.

So the pipeline works. What is weak is the medical interpretation.

## Round 2: the model card's recommended settings
The Hugging Face model card (read the same day) says to put the **image before the text** and to
sample with temperature 1.0, top_p 0.95 and **top_k 64**; it also describes an optional "thinking"
mode switched on with `<|think|>` at the start of the system prompt. My first round had put the
text first and had not sent top_k. I reran the same 7 images and 2 questions:

- **C1**: image first, top_k 64, up to 1024 new tokens (3 tries per question, 42 answers).
- **C2**: C1 plus thinking mode, up to 3500 tokens (42 answers).
- **C3**: image first, temperature 0 (deterministic, 1 try, 14 answers).
- The first round is the baseline (text first, 400 tokens, 42 answers).

| What I measured | Baseline | C1 card settings | C2 + thinking | C3 temp 0 |
|---|---|---|---|---|
| Answers that open with "I am an AI / I cannot..." | 37 of 42 | **0 of 42** | 3 of 42 | 0 of 14 |
| Answers with no description of the image | 14 of 42 | **0 of 42** | 2 of 42 | 0 of 14 |
| Collapsed lung named correctly (2 images) | 0 | 0 | 0 | 0 |
| Heart called normal size (it is enlarged) | 1 of 6 | 4 of 6 | 3 of 6 | 1 of 2 |
| Heart called enlarged | none clearly | 0 of 6 | 0 of 6 | 0 of 2 |
| Pacemaker/ICD claimed (images show ECG clips) | 7 of 42 | 5 of 42 | 7 of 42 | 4 of 14 |
| Normal control called normal / false alarms | 4 of 6 / 0 | 6 of 6 / 0 | 6 of 6 / 0 | 2 of 2 / 0 |
| Tuberculosis: bilateral/diffuse opacities described | 1 of 6 | 1 of 6 | **5 of 6** | 0 of 2 |
| Heart-failure image: surgical wires/clips from the bypass noticed | 1 of 6 | 1 of 6 | **6 of 6** | 1 of 2 |

How to read it:
- **Putting the image first removed the refusals.** The model now describes every scan. This was the
  biggest change, and it came from following the model card.
- **Thinking mode helped with widespread, hazy disease.** It described the bilateral opacities in
  tuberculosis and noticed the midline surgical wires or clips in all 6 answers on the
  heart-failure image (a real finding, since the source says the patient had bypass surgery). It costs about 5 times the output (841 tokens on average against
  168) and the reasoning comes back inside the reply text.
- **The big misses did not move.** No setting found the collapsed lung (0 of about 40 answers on
  the two pneumothorax images; one answer said "possible pneumothorax or pleural effusion" while
  describing an "increased opacity", the opposite of what the image shows). The enlarged heart was
  never called enlarged, and in half or more of the answers it was called normal. The pacemaker
  claims continued.
- **Temperature 0 was no better**, so random sampling does not explain the misses. They look
  systematic: the same wrong answer comes back every time.
- **No false alarms on the normal scan** in any setting.
- Sarcoidosis (subtle) was never recognised in any setting.

A pattern I suspect, from very few images: it does better at "hazy, denser than normal" than at
"dark where there should be lung" or "heart is too big". That is a hypothesis, not a finding.

## What the model card itself claims
Per the card (read via a helper and not re-checked line by line): the model is "a starting point"
for developers and is "not intended to directly inform clinical diagnosis". It reports for the 4B
model a macro F1 of 86.3 on MIMIC-CXR and 48.8 on CheXpert (top 5 conditions, classification-style
tests), and 82.3 on MedQA. It reports no scores for free-text description or report writing. So
my open-ended questions are not what the headline numbers measure. I have not tried
classification-style questions ("does this show cardiomegaly? yes or no") that look more like
those benchmarks.

## Limits of this test
7 images, one sampling setting, one system prompt, 3 tries each, one reader (me, not a clinician).
Several images carry equipment (leads, tubes) that may distract. Do not draw conclusions about
MedGemma in general from this.

## Ideas to extend it
Try yes/no questions per condition (closer to how the card's benchmarks work), more images per
finding, another model on the same images, and a patient-style versus a clinician-style question.

## Image credits (all from Wikimedia Commons)
| # | File | Author | License |
|---|---|---|---|
| 1 | [09-01-Pneumothorax.png](https://commons.wikimedia.org/wiki/File:09-01-Pneumothorax.png) | Hellerhoff | CC BY-SA 3.0 |
| 2 | [Chest radiograph of miliary tuberculosis 1.jpg](https://commons.wikimedia.org/wiki/File:Chest_radiograph_of_miliary_tuberculosis_1.jpg) | Herreros B, Plaza I, García R, Chichón M, Guerrero C, Pintor E | CC BY 4.0 |
| 3 | [Chest radiograph of a lung with Kerley B lines.jpg](https://commons.wikimedia.org/wiki/File:Chest_radiograph_of_a_lung_with_Kerley_B_lines.jpg) | Mikael Häggström | CC0 |
| 4 | [Chest X-ray of sarcoidosis nodules.png](https://commons.wikimedia.org/wiki/File:Chest_X-ray_of_sarcoidosis_nodules.png) | Mikael Häggström | CC0 |
| 5 | [ARDS X-Ray.jpg](https://commons.wikimedia.org/wiki/File:ARDS_X-Ray.jpg) | Samir | CC BY-SA 3.0 |
| 6 | [Chest x-ray - posteroanterior view.jpg](https://commons.wikimedia.org/wiki/File:Chest_x-ray_-_posteroanterior_view.jpg) | O'Dea | CC BY-SA 3.0 |
| 7 | [X-ray of pneumothorax in pneumocystis pneumonia.jpg](https://commons.wikimedia.org/wiki/File:X-ray_of_pneumothorax_in_pneumocystis_pneumonia.jpg) | Allen CM, AL-Jahdali HH, Irion KL, Al Ghanem S, Gouda A, Khan AN | CC BY 4.0 |

Larger files were scaled to 1200 px wide for the test; nothing else was changed.

## Cleanup
The GPU endpoint bills while it exists: delete the endpoint, its configuration and the model when
done, and revoke the Hugging Face token created for the lab.
