[← Previous: Home](README.md) | [Next: Step 00: System baseline →](00_system_baseline/STEP_00_SYSTEM_BASELINE.md)

# Glossary: every term in this project, in plain English

> **Reading order:** document 2 of 22.

Read this once before the code. You do not need to memorise it; come back whenever a word is unclear. Terms are grouped in the order you meet them.

---

## 1. The basics: what a model is

| Term | Plain meaning | Analogy |
|---|---|---|
| **LLM (Large Language Model)** | A program that predicts the next piece of text, over and over, to produce an answer. | Very advanced autocomplete. |
| **Model** | One specific trained LLM, such as `qwen3.5:0.8b`. It is a big file of numbers. | A trained brain saved to disk. |
| **Parameters / weights** | The numbers inside the model that were learned during training. "0.8B" means 0.8 billion of them. More parameters usually means smarter, but bigger and slower. | The strength of each connection in the brain. |
| **Token** | The unit a model reads and writes: a word or a piece of a word. `SELECT` may be one token; `customer_id` may be three. Speed, limits and cost are all counted in tokens. | Syllables, for a model. |
| **Tokenizer** | The tool that splits text into tokens and turns them into numbers, and back again. | A translator between text and numbers. |
| **Inference** | Using a trained model to get an answer. Nothing is learned. | Sitting an exam. |
| **Training** | Adjusting the weights so the model gets better at something. | Studying for the exam. |
| **Open-weight model** | A model whose weight file you can download and run yourself. | Owning the book instead of borrowing it. |
| **Licence (Apache 2.0)** | The legal terms for using a model. Apache 2.0 lets you use, change and share it, including commercially. | |

## 2. Running a model locally

| Term | Plain meaning |
|---|---|
| **Local model** | A model running on your own computer. No internet, no API fees, and your data never leaves the machine. |
| **Ollama** | A program that downloads, stores and runs models on your machine. It can only *run* models; it cannot train them. |
| **Server / client** | Ollama runs as a small server on your Mac (address `localhost:11434`). The `ollama` command and your Python scripts are clients that send it requests. |
| **API** | The agreed way for a program to ask another program for something. Our Python script uses Ollama's API. |
| **Pull** | Download a model (`ollama pull`). |
| **Tag** | The part after the colon in a model name. In `qwen3.5:0.8b`, the tag `0.8b` selects the size. |
| **Apple Silicon** | Apple's own chips (M1 to M5). |
| **Unified memory** | On Apple Silicon the CPU and GPU share one pool of RAM. There is no separate graphics memory, so a 36 GB Mac has 36 GB for everything combined. |
| **GPU** | The part of the chip that does many simple calculations at once. Models run far faster on it than on the CPU. |
| **MLX** | Apple's framework for running and training models on Apple Silicon. Ollama uses it underneath, and we use it directly for fine-tuning. |
| **MLX-LM** | The MLX add-on for language models: generate text, fine-tune, convert. |
| **Swap** | When RAM is full, macOS moves data to disk. It is very slow. Swap growing during training means the model is too big for the machine. |

## 3. Talking to a model

| Term | Plain meaning |
|---|---|
| **Prompt** | The text you send to the model. |
| **Messages** | A conversation as a list. Each message has a role and its content. |
| **Role: system** | Standing instructions: who the model is and how it should answer. |
| **Role: user** | The question or request. |
| **Role: assistant** | The model's reply. |
| **System prompt** | The content of the system message. |
| **Chat template** | The hidden formatting that turns the list of messages into the single block of text the model actually reads, with special marker tokens between roles. Each model family has its own. Using the wrong one makes a model behave badly. |
| **Context window** (`num_ctx`) | The maximum number of tokens the model can see at once: the prompt plus the answer. Anything beyond it is forgotten. |
| **Streaming** | Receiving the answer piece by piece as it is generated, instead of waiting for the whole thing. |
| **Thinking model** | A model trained to write out its reasoning before the final answer. Helpful on hard problems; on very small models it can loop endlessly. |
| **Hallucination** | When a model states something false with confidence. In Step 02 the model claimed to use a window function and then did not. |

## 4. Generation settings

| Term | Plain meaning |
|---|---|
| **Temperature** | How much randomness when choosing the next token. `0` always picks the most likely token, so answers are repeatable. Higher values are more varied and creative. We use `0` so comparisons are fair. |
| **`num_predict` (max tokens)** | A hard limit on how many tokens the model may generate. |
| **Sampling** | The process of choosing the next token from the model's probabilities. |
| **Modelfile** | A plain-text recipe (no file extension) that builds a new named model from a base model plus your system prompt and settings. The weights are not changed. |
| **Layers** | Ollama stores weights and settings as separate, shareable pieces, so a Modelfile-built model reuses the base weights and costs almost no extra disk. |

## 5. Model sizes and file formats

| Term | Plain meaning |
|---|---|
| **Quantization** | Storing each weight with fewer bits (for example 4 instead of 16) to make the model smaller and faster, with a small loss in quality. Like saving a photo as a JPEG. |
| **4-bit / 8-bit** | How many bits each weight uses after quantization. Fewer bits means smaller and slightly less accurate. |
| **GGUF** | A single-file model format used by llama.cpp and Ollama. |
| **Safetensors** | A safe, standard file format for model weights, used by Hugging Face and MLX. |
| **Hugging Face** | The website where models and datasets are shared. Think of it as GitHub for AI. |
| **llama.cpp** | A widely used engine for running models on ordinary computers. It provides the tools to convert models to GGUF. |

## 6. Fine-tuning

| Term | Plain meaning | Analogy |
|---|---|---|
| **Pretrained / base model** | A model already trained on a huge amount of general text. Our starting point. | A graduate with a general education. |
| **Fine-tuning** | Extra training on a small, focused dataset so the model gets better at one task. It changes the weights. | On-the-job training for a specialist role. |
| **SFT (Supervised Fine-Tuning)** | Fine-tuning with examples of input and the correct output. The standard method, and the one this project uses. | Learning from worked examples with answers. |
| **Prompt engineering** | Getting better results by changing what you say to the model. The weights do not change. | Giving clearer instructions. |
| **Full fine-tuning** | Updating every weight in the model. Needs a lot of memory and time. | Retraining the whole brain. |
| **PEFT** | Parameter-Efficient Fine-Tuning: any method that trains only a small number of weights. LoRA is the most popular. | |
| **LoRA (Low-Rank Adaptation)** | Freeze the original model and train small extra matrices that sit alongside it. Trains well under 1% of the weights, so it is fast and fits on a laptop. | Sticky notes added to a textbook instead of rewriting it. |
| **Adapter** | The small file of LoRA weights that training produces. Megabytes, not gigabytes. | The pack of sticky notes. |
| **Rank (r)** | The size of the LoRA matrices. Higher rank can learn more but uses more memory and can overfit. Typical values: 8, 16, 32. | How many sticky notes you allow. |
| **Alpha / scale** | How strongly the adapter's changes are applied to the model. | How bold the handwriting on the notes is. |
| **QLoRA** | LoRA on top of a quantized (4-bit) base model. Uses even less memory. | |
| **DoRA** | A LoRA variant that can learn slightly better at similar cost. | |
| **Fuse / merge** | Permanently combining the adapter into the base model to get one standalone model. | Printing a new edition with the notes included. |

## 7. Training vocabulary

| Term | Plain meaning |
|---|---|
| **Dataset** | The collection of examples used for training and testing. |
| **JSONL** | A text file with one JSON record per line. The format MLX-LM reads for training data. |
| **Train / validation / test split** | Three separate parts of the dataset. **Train** is what the model learns from. **Validation** is checked during training to spot problems. **Test** is kept hidden until the end for the final, honest score. |
| **Loss** | A number measuring how wrong the model's predictions are. Lower is better. Training tries to push it down. |
| **Training loss / validation loss** | Loss on the training data versus on the validation data. Watching both is how you detect overfitting. |
| **Overfitting** | The model memorises the training examples instead of learning the skill. Sign: training loss keeps falling while validation loss rises. Like a student who memorised last year's paper. |
| **Underfitting** | The model has not learned enough yet. Both losses are still high. |
| **Iteration / step** | One update of the weights. |
| **Batch size** | How many examples the model looks at for each update. Larger batches use more memory. |
| **Epoch** | One full pass through the whole training set. |
| **Learning rate** | How big each update is. Too high and training becomes unstable; too low and it is slow. |
| **Hyperparameters** | The settings you choose before training: rank, learning rate, batch size, iterations. |
| **Checkpoint** | A saved copy of the adapter during training, so you can resume or pick the best point. |

## 8. Measuring results

| Term | Plain meaning |
|---|---|
| **Baseline** | The score before your change. Without it you cannot prove anything improved. |
| **Evaluation (eval)** | Measuring the model on test questions with a defined scoring rule. |
| **Text-to-SQL** | The task in this project: turn an English question plus a database schema into a SQL query. |
| **Schema** | The description of a database's tables and columns. |
| **Execution accuracy** | Run the model's SQL and the correct SQL on a real database and check whether the results match. Our main score. |
| **Exact match** | Check whether the generated SQL text equals the reference text. Strict, and unfair to queries that are correct but written differently. |

---

## 9. Inside the model, and how training works (added in Step 05)

These terms explain what went wrong, and how it was fixed, in the first fine-tuning run.

### How a model is built

| Term | Plain meaning | Analogy |
|---|---|---|
| **Architecture** | The design of a model: what kinds of layers it has and how they connect. Two models of the same size can have different architectures. | The floor plan of a building. |
| **Layer** | One processing stage. Text passes through all layers in order, and each one refines the model's understanding a little. | One floor of the building. |
| **Transformer** | The standard architecture behind almost all modern LLMs. Its key part is attention. | |
| **Attention** | The mechanism that lets the model, while reading one token, look back at every earlier token and decide which ones matter. Very powerful, but the work grows with the *square* of the text length: twice as much text costs four times as much. | Re-reading the whole page before writing each word. |
| **Linear attention** | A family of cheaper replacements for attention whose cost grows in a straight line with text length: twice the text, twice the cost. | |
| **Gated DeltaNet** | The linear-attention design that Qwen3.5 uses in most of its layers (by default three of every four; the fourth uses normal attention). Instead of looking back at every earlier token, it keeps a small fixed-size **memory** and updates it once per token. "Delta" refers to the update rule: it corrects the memory by the difference between what it stored and what it should have stored. "Gated" means it has a control that decides how much old memory to keep or forget. | Keeping a running notebook: after each word, correct the notes and fade what is no longer needed, instead of re-reading the whole page. |
| **State** | The contents of that memory at a given token. | The notebook page as it stands right now. |
| **Hybrid architecture** | A model that mixes two kinds of layers. Qwen3.5 mixes Gated DeltaNet layers with normal attention layers to get most of the quality at lower cost. | |

**Why this mattered to us.** We did not choose Gated DeltaNet; it comes with Qwen3.5. It makes the model fast and light to *run*. But the software support for *training* it was less mature: the fast GPU routine used for running cannot be used in training, so the library falls back to a slow path that processes one token at a time and stores every intermediate memory state. That is what exhausted GPU memory in our first attempt.

### How training works

| Term | Plain meaning | Analogy |
|---|---|---|
| **Forward pass** | Running text through the model to get a prediction. | Answering a question. |
| **Gradient** | For each trainable weight, a number saying which direction to nudge it, and how much, to reduce the loss. | A hint: "a bit more of this, a bit less of that". |
| **Backward pass (backpropagation)** | Working backwards from the loss through every operation to compute the gradients. To do this the system must remember the intermediate results of the forward pass, which is why training needs far more memory than running. | Retracing your working to find where the mistake came from. |
| **Optimizer (Adam)** | The rule that uses the gradients to actually change the weights. Adam is the most common one. | The student applying the hints. |
| **Out of memory (OOM)** | The job asked for more memory than was available and crashed. | |
| **Metal** | Apple's system for running calculations on the GPU. Errors starting with `[METAL]` come from this layer. | |
| **Kernel (GPU kernel)** | A small hand-written, highly optimised GPU routine for one specific calculation. | A specialist tool instead of a general one. |
| **Smoke test** | A very short trial run to check that something works at all before starting the long job. | Turning the engine on before a long drive. |

### The settings that fixed the memory problem

| Setting | What it does | The trade-off |
|---|---|---|
| **Batch size 1** | Processes one example per step instead of four, so about a quarter of the memory. | Each step is based on one example, so it is noisier. |
| **Gradient accumulation** | Adds up the gradients from several small steps, then updates the weights once. With batch size 1 and accumulation 4, the model learns as if the batch size were 4. | No extra memory; same total work. |
| **Gradient checkpointing** | During the backward pass, recomputes intermediate results when needed instead of storing them all. | Less memory, more time. |
| **Fewer adapted layers (`num_layers`)** | Puts LoRA adapters on only the last few layers. Gradients only have to be traced back as far as the earliest adapted layer. | Less memory and faster, but the model has less freedom to change. |
| **Prompt masking (`mask_prompt`)** | Only the answer part of each example counts towards the loss. The model is not asked to learn to predict the question. | Focuses learning on what matters. Not a memory setting, but used in the same run. |

## 10. Running experiments (added in Step 06)

| Term | Plain meaning | Analogy |
|---|---|---|
| **Hyperparameter** | A setting you choose before training, such as scale, rank, learning rate or number of layers. Different from the weights, which the model learns. | The oven temperature, as opposed to the cake. |
| **Hyperparameter tuning** | Trying different settings to find what works best. | |
| **Scale (LoRA scale)** | The number the adapter's correction is multiplied by before it is added to the original layer's output: `output = original + scale × correction`. A volume knob for the adapter. It also makes every training step move the model further, so a high scale means big, rough steps. | Turning a tap: big turns overshoot, small turns settle. |
| **Catastrophic forgetting** | A model losing abilities it had before fine-tuning. One cause is an adapter that is too strong. | Cramming for one exam and forgetting another subject. |
| **Controlled experiment** | Changing exactly one thing between two runs, so any difference in the result has only one possible cause. | |
| **Hypothesis and prediction** | Writing down what you expect and why before you run the experiment, so the result is able to prove you wrong. | |
| **Sample size** | How many questions a score is based on. Bigger samples give steadier scores. | Tossing a coin 10 times vs 1,000 times. |
| **Statistical noise** | Movement in a score caused by which questions happened to be asked, not by any real difference between models. | |
| **Sign test (exact McNemar's test)** | A simple check: if two models were equally good, questions that changed outcome should split about evenly between fixed and broken. The test measures how surprising the actual split is. Questions both models get right, or both get wrong, are ignored, because they say nothing about which is better. | Checking whether a coin is fair. |
| **p-value** | How often luck alone would produce a result at least this strong. Below 0.05 is the usual line for "probably real". It says how sure, not how big. | |
| **Validation set vs test set** | Validation is for making choices (settings, checkpoints). Test is used once at the end for the final report. Choosing by test score leaks the test set into your decisions. | Practice papers vs the real exam. |
| **Regression** | Something that worked before a change and is broken after it. | |
| **Epoch** | One full pass through all the training examples. | Reading the whole textbook once. |
| **Learning curve** | The model's score measured at several points during training. | A child's marks on a test taken every week. |
| **Plateau** | A learning curve that has gone flat: more training no longer improves the score. | Marks that stop going up however much more you revise. |
| **Model capacity** | How much a model is able to learn and hold. Mostly set by its size (number of parameters). | How much a student of a given age can take in. |
| **Null result** | An experiment that shows no difference. Still useful: it rules an idea out. | |
| **QLoRA** | Training a LoRA adapter on top of a quantized (compressed) base model. The compressed model stays frozen; the adapter is trained at full quality. | Sticky notes on a photocopied textbook. |
| **Diminishing returns** | Each extra bit of effort buying less improvement than the one before. | The tenth hour of revision helping less than the first. |

## 11. Reading the failures (added in Step 10)

| Term | Plain meaning | Analogy |
|---|---|---|
| **Error analysis** | Reading and sorting a model's wrong answers to find out what kinds of mistake there are. | A doctor examining the patient before prescribing. |
| **Failure category** | A named kind of failure. You discover categories by reading examples, not by guessing. | Sorting returned exam papers into piles by type of mistake. |
| **Sampling** | Looking at a part of the data, chosen so that it represents the whole. | Tasting a spoonful of soup instead of the whole pot. |
| **Stratified sample** | A sample that takes a share from each group in proportion to its size. | Stirring the soup first, so the spoonful has a bit of everything. |
| **Annotation / manual review** | A person judging examples and recording a verdict. | A teacher marking by hand. |
| **Answer key error** | A mistake in the reference ("gold") answer. It makes a correct model answer look wrong. | A wrong answer printed at the back of the textbook. |
| **Strict scoring** | A marking rule that demands an exact match, and so rejects answers that are right but shaped differently. | Marking "4.0" wrong because the key says "4". |
| **Metric** | The rule that turns a model's answers into a score. Change the rule and the score changes, even though the answers do not. | The marking scheme for an exam. |
| **Strict vs lenient metric** | A strict metric demands an exact match. A lenient one accepts answers that are right in substance but shaped differently. | A marker who wants the answer word for word, vs one who checks you understood. |
| **Re-scoring** | Applying a new marking rule to saved model outputs, without running the model again. | Re-marking old exam papers with a new scheme. |
| **Unit test** | A small check with a known right answer, run automatically to confirm a piece of code behaves as intended. | A teacher marking a few sample papers to check the marking scheme works. |
| **Edge case** | An unusual input that code often handles badly: duplicates, ties, empty results. | The awkward question nobody thought to ask. |
| **Multiset (bag)** | A collection where duplicates are counted. Two identical rows are two rows, not one. | A bag of coins: three 1-rupee coins are still three coins. |
| **No-signal baseline** | A "model" that ignores the question and gives the same kind of answer every time. Its score is what you get for nothing. | Writing the same answer to every quiz question without reading it. |
| **Floor** | The lowest score a method gets without doing anything clever. Real scores should be read as "this much above the floor". | The marks you get for writing your name. |
| **Gaming a metric** | Scoring well by exploiting how the marking works instead of by being right. | Writing down everything you know and hoping the answer is in there somewhere. |
| **Latency** | How long one answer takes to arrive. | The wait between asking and being answered. |
| **SQL dialect** | The particular version of SQL a database speaks. A query that works in one database can fail in another. | British and American spelling: mostly the same, different in places. |

## 12. Confidence and voting (added in Step 14)

| Term | Plain meaning | Analogy |
|---|---|---|
| **Sampling** | Generating an answer with some randomness, so that asking again can give a different answer. | Answering quickly off the top of your head instead of carefully. |
| **Self-consistency (majority voting)** | Asking the model the same question several times and keeping the answer most attempts agree on. | Asking five people and going with the majority. |
| **Confidence signal** | A number that indicates how likely an answer is to be right. Here: how many of five attempts agreed. | How sure someone sounds, if that actually matched how often they were right. |
| **Calibration** | Whether confidence matches reality. A well-calibrated system that says "90% sure" is right about 9 times in 10. | A weather forecaster whose "70% chance of rain" days are rainy 70% of the time. |
| **Selective answering (abstention)** | Answering only when confident, and saying "I'm not sure" otherwise. | A student who leaves a question blank instead of guessing. |
| **Coverage** | The share of questions that get an answer when the system is allowed to decline. | How many exam questions were attempted. |
| **Systematic vs random error** | A systematic error is the same mistake every time. A random error varies from one attempt to the next. Voting only helps with random errors. | Believing 7 × 8 is 54 (systematic) vs a slip of the pen (random). |
| **Upper bound (oracle)** | The best score a method could reach if everything went perfectly. A ceiling to compare against, not something you can achieve. | The mark you would get if you always chose your best draft. |

## 13. Examples in the prompt (added in Step 15)

| Term | Plain meaning | Analogy |
|---|---|---|
| **Zero-shot** | Asking the model with no examples. | A closed-book exam. |
| **Few-shot prompting** | Putting a few solved examples in the prompt before the real question. "Shot" means "example". | An open-book exam with worked examples. |
| **In-context learning** | A model picking up a pattern from examples in its prompt, without any training. The weights do not change. | Copying the method from the example on the board. |
| **Retrieval** | Searching a collection to find the items most relevant to a question. | Looking up the right page in a textbook. |
| **Dynamic few-shot** | Choosing different examples for each question, the ones most like it, instead of always using the same ones. | A tutor picking examples that match today's problem. |
| **TF-IDF** | A way of scoring how alike two texts are by their shared words, where rare words count for more than common ones. | Two people both saying "the" means nothing; both saying "retinopathy" means a lot. |
| **Cosine similarity** | A number from 0 to 1 saying how alike two weighted word lists are. | A match score. |
| **Embeddings** | Turning text into lists of numbers that capture meaning, so that words with similar meanings come out close together even when they are spelled differently. | Placing every sentence on a map where similar ideas sit near each other. |
| **RAG (retrieval-augmented generation)** | The general idea of fetching relevant material and giving it to the model along with the question. Dynamic few-shot is one form of it. | Letting the model consult its notes before answering. |
| **Example library (knowledge base)** | The collection of solved examples that gets searched. A bigger one gives closer matches. | A bookshelf versus a whole library. |
| **Near-duplicate** | Two items that are almost the same, differing by a word or a punctuation mark. | The same exam question with a comma moved. |
| **Data contamination** | Test questions, or close copies of them, reaching the model through its training data or its prompt. It makes scores look better than they are. | Finding tomorrow's exam paper in your revision notes. |
| **Ablation** | Removing one part of a system to see how much it was contributing. | Taking one ingredient out of a recipe to see if anyone notices. |

## 14. More training data (added in Step 17)

| Term | Plain meaning | Analogy |
|---|---|---|
| **Winner's curse (selection bias)** | When you pick the best of several tries, its score on the data you picked it with is higher than its true level. | Taking a quiz four times and reporting only the best mark. |
| **Pre-declared choice** | Deciding which version you will test before you see any result, so the result cannot steer the choice. | Naming your runner before the race, not after. |
| **Neutral ground** | Data that neither side of a comparison was tuned or chosen on. | A match played at a stadium that is home to neither team. |
| **Data scaling experiment** | Training on different amounts of data to see how the score responds. | Checking whether 10 hours of practice beats 2. |
| **Saturation** | The point where more training data stops improving the score. | A sponge that is already full. |
| **Leak filter** | A check that removes exam questions, and close copies of them, from the training data. | Making sure tomorrow's exam paper is not in the revision pack. |
| **Text normalisation** | Cleaning text (lowercase, no punctuation, single spaces) so small differences do not hide a match. | Treating "Hello!" and "hello" as the same word. |

## 15. Combining levers (added in Step 18)

| Term | Plain meaning | Analogy |
|---|---|---|
| **Stacking levers** | Using two improvements together and checking whether their gains add up. | Wearing a coat and a jumper: warmer than either, but not twice as warm. |
| **Overlapping gains** | Two improvements that fix the same mistakes, so having both adds little. | A tutor and a textbook that teach you the same ten facts. |
| **Statistical tie** | Two scores whose gap is small enough to be luck. Neither can be called better. | Two runners finishing so close that the stopwatch cannot separate them. |
| **Cost-based choice** | Choosing between equally accurate options by memory, speed and effort. | Two routes that take the same time: pick the cheaper one. |
| **Training-free pipeline** | A system built from a downloaded model, a library and a search, with no fine-tuning. | Cooking from ready ingredients and a recipe book, with no cooking class. |

## 16. Searching by meaning (added in Step 19)

| Term | Plain meaning | Analogy |
|---|---|---|
| **Embedding model** | A small model that reads a sentence and outputs a list of numbers standing for its meaning. It does not write text. | A machine that pins each sentence onto a map. |
| **Vector** | A list of numbers. An embedding is a vector. | The map coordinates of a pin. |
| **Dimensions** | How many numbers are in the vector (384 in Step 19). | A map with 384 directions in place of two. |
| **Dot product** | Multiplying two vectors number by number and adding up. For vectors scaled to length 1 it equals the cosine similarity. | A quick way to measure how far apart two pins are. |
| **Lexical search** | Search that matches the words themselves. TF-IDF is one kind. | Finding a book by words in its title. |
| **Semantic search (vector search)** | Search that matches meaning, by finding the nearest vectors. | Finding a book by what it is about. |
| **Hybrid search** | Combining lexical and semantic search scores. | Asking two librarians and merging their lists. |
| **Vector cache (index)** | The saved vectors for a whole library, computed once and reused. | Pinning the whole library on the map ahead of time. |
| **Padding and attention mask** | Padding fills short sentences so a batch lines up; the mask tells the model which parts are filler. | Blank squares on a form, marked "leave empty". |
| **Null result** | An experiment where the change made no measurable difference. | Changing your running shoes and finishing in the same time. |

## 17. Adapter size (added in Step 20)

| Term | Plain meaning | Analogy |
|---|---|---|
| **Rank, revisited** | The width of LoRA's two thin tables. Rank 32 holds four times what rank 8 holds, in a file four times the size. | Lines per page in the student's notebook. |
| **Alpha / rank scaling** | In many tools the adapter's strength is `alpha` divided by rank, so a bigger adapter is not also a stronger one. MLX multiplies by `scale` directly and does not divide. | Asking a bigger choir to sing more softly so the overall volume stays the same. |
| **Confound** | A second thing that changed together with the one being tested, so the result cannot be credited to either. | Changing your shoes and your route on the same day, then wondering why the run was slower. |
| **Capacity (of an adapter)** | How much the adapter is able to learn and hold. Set by rank and the number of layers. | How much a notebook can hold. |
| **Smoke test** | A very short run to check that nothing crashes before starting the long one. | Starting the car before a long trip. |

## How the pieces fit together

```
Base model (pretrained)
      |
      |-- Step 01-02: run it and prompt it          (Ollama, Modelfile)     weights unchanged
      |-- Step 03-04: dataset + baseline score      (JSONL, evaluation)
      |-- Step 05-06: fine-tune with LoRA           (MLX-LM)                produces an adapter
      |-- Step 07:    fuse adapter, export          (GGUF / Safetensors)    back into Ollama
      '-- Step 08:    score again, compare          (before vs after)
```

*This glossary grows with the project. New terms are added as each step introduces them.*

---

[← Previous: Home](README.md) | [Next: Step 00: System baseline →](00_system_baseline/STEP_00_SYSTEM_BASELINE.md)
