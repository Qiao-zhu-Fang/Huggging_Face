### Key Observations:

#### Entity Types: 

Only 2 classes - Chemical and Disease

#### Data Size: 

1,500 total samples (500 each for train/validation/test)

#### Text Length: 

Average approximately 14 tokens, maximum 50 tokens (very short texts!)

#### Label Distribution:

O tags: 18,165

B-Chemical: 1,345

B-Disease: 1,011

#### Class Imbalance:

 O tags significantly outnumber entity tags (~10:1 ratio)

### Model Selection Recommendations

recommend lightweight models

#### Primary Choice: DistilBERT

- Texts average only approximately 14 tokens - no need for large, complex models
- DistilBERT excels with short text sequences
- Fast training and low inference costs
- Well-suited for small datasets (1,500 samples)
- Sufficient capacity for this relatively simple 2-class NER task



#### Alternative: BioMed-RoBERTa-base

- Specifically pre-trained on biomedical literature

- Better understanding of medical terminology and context

- While larger than DistilBERT, still reasonable for this scale

- Domain adaptation provides potential accuracy benefits

  

#### Alternative: BioBERT

- Proven Domain Expertise
- Superior Performance on Medical NER
- Direct Task Relevance
- Quality vs. Cost Trade-off



### Models to Avoid:

- BERT-large, GPT-3, etc. (overly complex for our task)
- Models designed for long documents (our data is very short)
- Very large architectures (computational overkill)



##### Start with DistilBERT first → if the results are not satisfactory → then try BioMed-RoBERTa or BioBert

This way we can validate the approach with lower costs initially, then decide whether we need a more specialized model.