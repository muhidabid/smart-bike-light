# Perception for Smart Bike Lights

A vision based adaptive bicycle headlight system. A residual CNN classifies camera scenes into `off`, `dim`, and `high` beam states. The live pipeline reads an ESP32-CAM stream on a Raspberry Pi and controls the headlights through GPIO.

The current model is trained on BDD100K images with beam labels derived from time of day and nearby road users. The repository includes training, evaluation, live inference, hardware code, and ablation tools.

  <img width="1335" height="618" alt="image" src="https://github.com/user-attachments/assets/602592d1-3623-42e8-8eb5-dad582c35f72" />

  <img width="10145" height="14252" alt="Smart Bike Lights Poster" src="https://github.com/user-attachments/assets/618d114b-d091-415b-a133-f19f66845a6a" />

- [Slides, Images, Results](https://docs.google.com/presentation/d/1-4bWkIgyIyGEgHAiOdzEEREoCk0vz1lgCNl6Z30xy8Q/edit?usp=sharing)
- [Project poster (PDF)](docs/Smart%20Bike%20Lights%20Poster.pdf)
- [Setup, usage, model details, and results](PROJECT_GUIDE.md)
- [Ablation suite instructions](ablation/README.md)

The reported v3.1 test accuracy is **93.99%** on the derived-label BDD100K test split. See the [full project guide](PROJECT_GUIDE.md) for the dataset assumptions, limitations, and reproducibility details.
