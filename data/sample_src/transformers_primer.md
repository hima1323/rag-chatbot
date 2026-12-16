# Transformers: A Primer
Study notes on the Transformer architecture and the ideas around it.

## 1. Why attention?
Recurrent networks read a sentence one token at a time, so information from early tokens must survive many steps and training cannot be parallelised across the sequence. The Transformer, introduced in the 2017 paper "Attention Is All You Need" by Vaswani and colleagues, replaces recurrence with attention, letting every token look at every other token in a single step.

## 2. Scaled dot-product attention
Each token is projected into a query, a key and a value vector. The attention weights are the softmax of the dot products between a query and all keys, divided by the square root of the key dimension. The division by the square root of the key dimension stops the dot products from growing large, which would push the softmax into regions with tiny gradients. The output is the weighted sum of the value vectors.

\page

## 3. Multi-head attention
Instead of one attention function, the model runs several in parallel, called heads. The original base model used 8 heads with a model dimension of 512, so each head works in 64 dimensions. Different heads can learn different relations, such as syntax or coreference.

## 4. Positional encoding
Attention by itself ignores word order. The original Transformer adds sinusoidal positional encodings to the token embeddings, using sine and cosine functions of different frequencies. Many later models instead learn position embeddings, or use rotary position embeddings (RoPE), which rotate the query and key vectors by an angle that depends on position.

## 5. The rest of a block
Each layer also has a position-wise feed-forward network, residual connections and layer normalisation. In the base model the feed-forward inner dimension is 2048. The encoder and decoder each stack 6 identical layers.

\page

## 6. Encoders, decoders and both
Encoder-only models such as BERT are trained with masked language modelling, where about 15 per cent of tokens are hidden and predicted. Decoder-only models such as GPT predict the next token and use causal masking, so a token cannot attend to later tokens. Encoder-decoder models such as T5 frame every task as text-to-text.

## 7. Cost of attention
Self-attention compares every pair of tokens, so its time and memory grow quadratically with sequence length. FlashAttention reduces memory traffic by computing attention in tiles that fit in fast on-chip memory, without changing the result.

\page

## 8. Retrieval-augmented generation
Retrieval-augmented generation (RAG), proposed by Lewis and colleagues in 2020, combines a retriever with a generator: relevant passages are fetched from an external collection and given to the language model as context. RAG lets a model use private or recent documents without retraining, and makes answers easier to check because they can cite their sources.

A typical RAG system splits documents into chunks, embeds them with a bi-encoder, retrieves the nearest chunks for a question, optionally reranks them with a cross-encoder, and then generates an answer. Hybrid search, which combines keyword search such as BM25 with dense vectors, is more robust than either alone because keywords catch rare names and numbers while dense vectors catch paraphrases.
