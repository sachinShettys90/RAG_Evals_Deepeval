1.
src\retriever.py --> which  loads the youtube transcripts and creates embedding in the chroma vector store using embedding model="text-embedding-3-large"  retrives top 5 results from that 




2.
goldens\generate_goldens_DeepEval.py-----> This helps us to generate the golden data set using deepeval.synthesizer and generates the  json file goldens\retriever_deepeval_goldens.json

3.
DeepEval ------> we are using eval_retriever.py to evaluate the retriever.py using retriever_golden.json file input which is having golden data set 

to run the eval_retriever.py use this python -m evals.eval_retriever 

Output from this deepeval matric with threshold=0.7 , chunksize=750, chunkoverlap=100 and K=5


╭─────────────────────────────────────────────────────────────────────────────────────────────╮
│ 🚀 DeepEval Evaluation Results                                                              │
╰─────────────────────────────────────────────────────────────────────────────────────────────╯
╭─────────────────────────────────────────────────────────────────────────────────────────────╮
│ ✅ test_case_0 (Passed 2 metrics)                                                           │
╰─────────────────────────────────────────────────────────────────────────────────────────────╯
╭─────────────────────────────────────────────────────────────────────────────────────────────╮
│                                                                                             │
│  ❌ test_case_1                                                                             │
│  ├──   Input:              faithfulness vs groundedness kya hota hai?                       │
│  │     Actual Output:      (generator not evaluated in this run)                            │
│  │     Expected Output:    Faithfulness, which is sometimes also called groundedness,       │
│  │                         means that the answer was generated on the basis of the given    │
│  │                         context—the relevant retrieved documents—and that no extra       │
│  │                         facts were invented beyond what the context contained. For       │
│  │                         example, if someone asks the duration of the machine learning    │
│  │                         course and the retrieved document says 3 weeks, the answer       │
│  │                         should state that the duration is 3 weeks and nothing more.      │
│  │                         It should not add unrelated extra information, like saying       │
│  │                         it's a great course or pitching the Python course. The answer    │
│  │                         must stay grounded in the context.                               │
│  └── Metrics                                                                                │
│       Status ┃ Metric               ┃ Score ┃ Threshold ┃ Reason                            │
│      ━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  │
│        FAIL  │ Contextual Recall    │ 0.60  │ 0.70      │ The score is 0.60 because while   │
│              │                      │       │           │ the expected output effectively   │
│              │                      │       │           │ discusses faithfulness and        │
│              │                      │       │           │ groundedness as outlined in       │
│              │                      │       │           │ node(s) in retrieval context,     │
│              │                      │       │           │ some sentences, such as those     │
│              │                      │       │           │ about evaluating the dashboard    │
│              │                      │       │           │ and teaching problems, do not     │
│              │                      │       │           │ align with the core focus of      │
│              │                      │       │           │ the context.                      │
│        PASS  │ Contextual Precision │ 0.92  │ 0.70      │ The score is 0.92 because the     │
│              │                      │       │           │ relevant nodes ar...              │
│                                                                                             │
╰─────────────────────────────────────────────────────────────────────────────────────────────╯
╭─────────────────────────────────────────────────────────────────────────────────────────────╮
│ ✅ test_case_2 (Passed 2 metrics)                                                           │
╰─────────────────────────────────────────────────────────────────────────────────────────────╯
╭─────────────────────────────────────────────────────────────────────────────────────────────╮
│ ✅ test_case_3 (Passed 2 metrics)                                                           │
╰─────────────────────────────────────────────────────────────────────────────────────────────╯
╭─────────────────────────────────────────────────────────────────────────────────────────────╮
│ ✅ test_case_4 (Passed 2 metrics)                                                           │
╰─────────────────────────────────────────────────────────────────────────────────────────────╯
╭─────────────────────────────────────────────────────────────────────────────────────────────╮
│                                                                                             │
│  ❌ test_case_5                                                                             │
│  ├──   Input:              if a model tops all the benchmarks, why wouldn't i just pick     │
│  │                         it for my project?                                               │
│  │     Actual Output:      (generator not evaluated in this run)                            │
│  │     Expected Output:    The model that tops the benchmarks isn't always the best         │
│  │                         choice for your specific task. In the Zomato email-routing       │
│  │                         example, model A was a big top-of-the-leaderboard model that     │
│  │                         beat the smaller, cheaper model B on every benchmark, so the     │
│  │                         obvious choice seemed to be model A. But when you build your     │
│  │                         own golden dataset for your actual task and run both models      │
│  │                         on it, the accuracy difference turns out to be small, while      │
│  │                         the smaller model is much cheaper and faster. So for that        │
│  │                         specific task the smaller, cheaper model is the better value,    │
│  │                         even though it is weaker overall. If you had relied only on      │
│  │                         benchmarks you would have chosen the bigger model—it is the      │
│  │                         custom eval on your own data that reveals the cheaper model      │
│  │                         is better for your work.                                         │
│  └── Metrics                                                                                │
│       Status ┃ Metric               ┃ Score ┃ Threshold ┃ Reason                            │
│      ━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  │
│        PASS  │ Contextual Recall    │ 0.78  │ 0.70      │ The score is 0.78 because while   │
│              │                      │       │           │ many sentences ...                │
│        FAIL  │ Contextual Precision │ 0.58  │ 0.70      │ The score is 0.58 because while   │
│              │                      │       │           │ there are relevant nodes that     │
│              │                      │       │           │ effectively address the input     │
│              │                      │       │           │ question, there are also          │
│              │                      │       │           │ several irrelevant nodes that     │
│              │                      │       │           │ rank higher than some relevant    │
│              │                      │       │           │ ones. Specifically, the first     │
│              │                      │       │           │ node discusses challenges in      │
│              │                      │       │           │ evaluating models but does not    │
│              │                      │       │           │ directly answer the question,     │
│              │                      │       │           │ which lowers the score. In        │
│              │                      │       │           │ contrast, the second and third    │
│              │                      │       │           │ nodes provide strong reasoning    │
│              │                      │       │           │ for why the top model may not     │
│              │                      │       │           │ be the best choice, emphasizing   │
│              │                      │       │           │ that 'benchmark performance may   │
│              │                      │       │           │ not transfer to real              │
│              │                      │       │           │ applications' and providing a     │
│              │                      │       │           │ clear example of model            │
│              │                      │       │           │ selection. However, the           │
│              │                      │       │           │ presence of three irrelevant      │
│              │                      │       │           │ nodes in the top five rankings    │
│              │                      │       │           │ affects the overall precision.    │
│                                                                                             │
╰─────────────────────────────────────────────────────────────────────────────────────────────╯
╭─────────────────────────────────────────────────────────────────────────────────────────────╮
│ ✅ test_case_6 (Passed 2 metrics)                                                           │
╰─────────────────────────────────────────────────────────────────────────────────────────────╯
╭─────────────────────────────────────────────────────────────────────────────────────────────╮
│ ✅ test_case_7 (Passed 2 metrics)                                                           │
╰─────────────────────────────────────────────────────────────────────────────────────────────╯
╭─────────────────────────────────────────────────────────────────────────────────────────────╮
│ ✅ test_case_8 (Passed 2 metrics)                                                           │
╰─────────────────────────────────────────────────────────────────────────────────────────────╯
╭─────────────────────────────────────────────────────────────────────────────────────────────╮
│ ✅ test_case_9 (Passed 2 metrics)                                                           │
╰─────────────────────────────────────────────────────────────────────────────────────────────╯
╭─────────────────────────────────────────────────────────────────────────────────────────────╮
│ ✅ test_case_10 (Passed 2 metrics)                                                          │
╰─────────────────────────────────────────────────────────────────────────────────────────────╯
╭─────────────────────────────────────────────────────────────────────────────────────────────╮
│ ✅ test_case_11 (Passed 2 metrics)                                                          │
╰─────────────────────────────────────────────────────────────────────────────────────────────╯
╭─────────────────────────────────────────────────────────────────────────────────────────────╮
│                                                                                             │
│  ❌ test_case_12                                                                            │
│  ├──   Input:              Why does this course use DeepEval instead of RAGAS?              │
│  │     Actual Output:      (generator not evaluated in this run)                            │
│  │     Expected Output:    The course uses DeepEval for two reasons: RAGAS was already      │
│  │                         covered in the advanced RAG course, and DeepEval has a           │
│  │                         broader scope that supports agents, multi-turn chatbots, and     │
│  │                         non-LLM applications. DeepEval is also built on top of           │
│  │                         pytest, the standard Python testing library, which makes it      │
│  │                         familiar to anyone who has done software testing.                │
│  └── Metrics                                                                                │
│       Status ┃ Metric               ┃ Score ┃ Threshold ┃ Reason                            │
│      ━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  │
│        FAIL  │ Contextual Recall    │ 0.50  │ 0.70      │ The score is 0.50 because while   │
│              │                      │       │           │ the first sentence about          │
│              │                      │       │           │ DeepEval's broader scope aligns   │
│              │                      │       │           │ with node 1's mention of agents   │
│              │                      │       │           │ and multi-turn chatbots, the      │
│              │                      │       │           │ second sentence regarding         │
│              │                      │       │           │ pytest does not fully connect     │
│              │                      │       │           │ to the retrieval context, which   │
│              │                      │       │           │ primarily focuses on DeepEval     │
│              │                      │       │           │ and RAGAS.                        │
│        PASS  │ Contextual Precision │ 1.00  │ 0.70      │ The score is 1.00 because all     │
│              │                      │       │           │ relevant nodes ar...              │
│                                                                                             │
╰─────────────────────────────────────────────────────────────────────────────────────────────╯
╭─────────────────────────────────────────────────────────────────────────────────────────────╮
│ ✅ test_case_13 (Passed 2 metrics)                                                          │
╰─────────────────────────────────────────────────────────────────────────────────────────────╯
╭─────────────────────────────────────────────────────────────────────────────────────────────╮
│ ✅ test_case_14 (Passed 2 metrics)                                                          │
╰─────────────────────────────────────────────────────────────────────────────────────────────╯
╭─────────────────────────────────────────────────────────────────────────────────────────────╮
│ Aggregate Metrics                                                                           │
│                                                                                             │
│  Metric                   ┃ Average Score    ┃ Pass Rate                          ┃ Total   │
│ ━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━ │
│  Contextual Recall        │ 0.90             │ 86.67% | passed=13 | failed=2      │ 15      │
│  Contextual Precision     │ 0.93             │ 93.33% | passed=14 | failed=1      │ 15      │
╰─────────────────────────────────────────────────────────────────────────────────────────────╯

Warning: Could not load test run from disk: Shared locks on Windows require the win32 extra 
(pywin32); msvcrt provides no true shared lock. Install it with: pip install "portalocker"
Warning: Could not load test run from disk: Shared locks on Windows require the win32 extra 
(pywin32); msvcrt provides no true shared lock. Install it with: pip install "portalocker"

⚠ WARNING: No prompts logged.
» Log prompts to evaluate and optimize your prompt templates and models.

================================================================================


✓ Evaluation completed 🎉! (time taken: 15.63s | token cost: 0.0152163 USD)
» Test Results (15 total tests):
   » Pass Rate: 80.0% | Passed: 12 | Failed: 3

 ================================================================================ 

» Want to share evals with your team, or a place for your test cases to live? ❤️ 🏡
  » Run 'deepeval view' to analyze and save testing results on Confident AI.



============================================================
retriever  (per-metric summary)
============================================================
  Contextual Recall          pass_rate=   87%  avg=0.90  n=15
  Contextual Precision       pass_rate=   93%  avg=0.93  n=15






  NOTE: TO increase the recall and precision we have to change the parameters , deletet the chroma vector store and run the evaluation again

  Output from this deepeval matric with threshold=0.7 , chunksize=750--->1000, chunkoverlap=100--->150 and K=5 and eval retriever(chunksize=750--->1000, chunkoverlap=100--->150) and we also can change embedding model 



✓ Evaluation completed 🎉! (time taken: 12.08s | token cost: 0.0163047 USD)
» Test Results (15 total tests):
   » Pass Rate: 86.67% | Passed: 13 | Failed: 2

 ================================================================================ 

» Want to share evals with your team, or a place for your test cases to live? ❤️ 🏡
  » Run 'deepeval view' to analyze and save testing results on Confident AI.



============================================================
retriever  (per-metric summary)
============================================================
  Contextual Recall          pass_rate=   93%  avg=0.91  n=15
  Contextual Precision       pass_rate=   87%  avg=0.89  n=15
============================================================


NOTE3: with reranker 
CR=.99 and CP =.85  which improved 

NOTE4: we can still improve the CR and CP with 
1.Changing embedding model from small to large
2.with K=3 and change in reranker
