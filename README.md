-
# Contrastive Language-Image Pretraining like model for a text-to-image retrieval with the ROCOv2 dataset (Radiology Object in COntext version 2).

## Introduction

ROCOv2 is a multimodal dataset consisting of radiological images and associated medical concepts and captions extracted from the PMC Open Access Subset (citation). It contains 79,789 radiological images, each with a corresponding caption and medical concepts.

The goal of this analysis is to apply a CLIP based architecture (citation) to project both images and text embeddings into the same vectoriel space, thanks to a pre-trained text encoder (citation) and a ViT (citation).The aim of the CLIP model is to modify based on a contrastive loss function the weights of the projection head and of both models backbone to favor dimensionnaly close projections of corresponding images and texte. 


Since a CLIP notebook ReadMe can't exist without this image, here it is :

![image](clip.jpeg)




**This project being a side project I made to get hands on deep learning and not a real research one, it is of course neither optimized nor fully trained (3 epochs only on my laptop GPU). I used defaults settings and the default CLIP architecture, although better use of models, data and architectures are available now, see the Limitations part**




### Dataset Statistics

* 79,789 radiological images
* 59,958 images in the training set
* 9,904 images in the validation set
* 9,927 images in the test set
* 1,947 unique CUIs overall
* 1,947 CUIs in the training set
* 1,760 CUIs in the validation set
* 1,754 CUIs in the test set

Link: https://huggingface.co/datasets/eltorio/ROCOv2-radiology

## Results

![image]()



## Limitations of CLIP in biology

Read : MedCLIP: Contrastive Learning from Unpaired Medical Images and Text (Wang et al, 2022), great article

* Clip-based architectures need a lot of data to have efficient zero shot performances (and not just retrieval task on the data it has been trained on), but medical data aren't the kind of data that can be scraped online

* For the loss to successfully train the model, when you compute the cosine similarity matrix you want to have only the pair between one image and it's caption as a positive example, all remaining images and captions being negatives examples. But as the captions are different but can be semantically very close, this is probably not the case in many batchs. The authors of the paper above found a nice solution to partially overcome this with a similarity matrix on the captions.


## Citation

Pelka, O., Menze, B. H., & Rexhausen, S. E. (2023). Radiology Objects in COntext version 2 (ROCOv2): A multimodal dataset for medical image analysis. 

## License

The ROCOv2 dataset is licensed under the CC BY-NC-SA 4.0 license.

## Acknowledgments

Thanks to the contributors behind RocoV2, to the great book "Hands-On Machine Learning With Scikit-Learn and Pytorch", to some similar notebooks I found online and the holy trinity Claude, ChatGPT and Gemini for the guidance.
