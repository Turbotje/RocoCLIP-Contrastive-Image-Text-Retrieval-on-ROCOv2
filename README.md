# RocoCLIP: Contrastive Image–Text Retrieval on ROCOv2

![Text-to-Image Retrieval Example](docs/T2I_retrievalEX1.png)

## Introduction

**ROCOv2** (*Radiology Objects in COntext version 2*) is a multimodal medical dataset of radiological images paired with captions and UMLS medical concepts (CUIs) extracted from the PMC Open Access Subset.

This project applies a CLIP-style contrastive learning setup (Radford et al. 2021) to map radiological images and clinical captions into a shared embedding space using a pre-trained biomedical text encoder (BiomedBERT, Gu et al., 2020) and a Vision Transformer (VIT-B/16, Dosovitskiy et al., 2021) with projection heads.

![CLIP Architecture Overview](docs/clip.jpeg)

Training uses a symmetric contrastive loss so matched image–caption pairs move closer together in the shared embedding space while unmatched pairs within the batch are pushed apart.

> **Disclaimer:** This is only a hands-on learning side project trained on a single 8go GPU for only 4 epochs with basic settings, not a real project. 

### Dataset Statistics

- **Total images:** 79,789 radiological images
- **Train / Validation / Test splits:** 59,958 / 9,904 / 9,927
- **Source:** [eltorio/ROCOv2-radiology on Hugging Face](https://huggingface.co/datasets/eltorio/ROCOv2-radiology)

## Results

### Training Logs

![Training Loss and Accuracy Curves](docs/training_logs.png)

![Validation Recall Curves](docs/recall_logs.png)

Given the gap of training data here versus the 400M image–text pairs in the OpenAI orginial paper, and the fine-grained nature of radiology scans, the results observed here are not unexpected.

Even when exact top-1 caption retrieval is noisy at this early stage, the model begins grouping semantically related scans and captions (such as shared modalities or anatomical regions) and improving recall across epochs. Key takeaways from this baseline include:

- **False negatives in-batch:** Because standard CLIP treats every off-diagonal pair in a batch as a negative, distinct captions describing similar findings or generic imaging views can act as false negatives and push related pairs apart.


- **Hyperparameters & schedule:** I did not played with hyperparameters, data augmentation ... so improvments can also be made in this direction


Here are some fancy results from the model, that can be generated with the **retrieval** notebook in /Demo

![Image-to-Text Retrieval Example 1](docs/I2T_retrievalEX1.png)

![Image-to-Text Retrieval Example 2](docs/I2T_retrievalEX2.png)



## Limitations & Domain Considerations

*See also: [MedCLIP: Contrastive Learning from Unpaired Medical Images and Text](https://arxiv.org/abs/2204.10987) (Wang et al., 2022).*

- **Data scale & availability:** Contrastive vision–language models typically rely on massive web-scale pretraining for strong zero-shot generalization, whereas curated medical imaging datasets are much smaller and harder to source due to privacy and domain constraints.
- **Semantic false negatives & CUI overlap:** Many ROCOv2 captions share clinical phrasing, modalities, or underlying UMLS concepts (CUIs) across different cases. Masking or weighting negatives using caption or CUI similarity—as explored in medical contrastive work like MedCLIP—is a promising direction to reduce noisy gradients.

## Citation

Rocov2 dataset :

> Pelka, O., Menze, B. H., & Rexhausen, S. E. (2023). *Radiology Objects in COntext version 2 (ROCOv2): A multimodal dataset for medical image analysis*.

## License

The ROCOv2 dataset is distributed under the **CC BY-NC-SA 4.0** license. Please check the dataset terms before using or redistributing data or derivatives.

## Acknowledgments

Thanks to the creators and maintainers of **ROCOv2**, the authors of *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, and open notebooks that helped guide early experimentation. I also used LLM for coding assistance, debugging and brainstorming.