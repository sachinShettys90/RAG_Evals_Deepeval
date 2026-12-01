1.
src\retriever.py --> which  loads the youtube transcripts and creates embedding in the chroma vector store using embedding model="text-embedding-3-large"  retrives top 5 results from that 




2.
goldens\generate_goldens_DeepEval.py-----> This helps us to generate the golden data set using deepeval.synthesizer and generates the  json file goldens\retriever_deepeval_goldens.json

