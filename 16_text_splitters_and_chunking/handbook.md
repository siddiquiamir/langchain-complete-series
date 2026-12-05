# RAG Chunking Handbook

## Recursive Splitting
RecursiveCharacterTextSplitter tries paragraph breaks, then newlines, then spaces so sentences stay intact.
Adding a 15 percent chunk overlap prevents facts at chunk boundaries from being cut in half.

## Token Budgets
TokenTextSplitter measures tokens with tiktoken cl100k_base instead of raw character count.
This guarantees every chunk fits cleanly inside embedding and LLM context windows.

## Small-to-Big Retrieval
Small-to-big chunking indexes compact child chunks for sharp vector matching while keeping a parent_id link.
At generation time, the pipeline swaps the matched child chunk for its richer parent section.
