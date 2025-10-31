# Detector de Veículos com YOLOv8 e YouTube Live

Este projeto detecta **veículos em tempo real** a partir de uma live do **YouTube**, utilizando o modelo **YOLOv8** (Ultralytics).  
Ele identifica carros, caminhões, ônibus e motos, estima a cor predominante e registra os dados em um arquivo CSV.

---

## Funcionalidades

- Detecção de veículos em tempo real via **stream do YouTube**
- Identificação da **cor predominante**
- Registro automático em `detecao_veiculos.csv`

---

## Instalação

1. Certifique-se de ter o Python 3.10+ instalado.

2. Ative o ambiente virtual existente:
   ```bash
   # Windows
   env\Scripts\activate

   # Linux ou Mac
   source env/bin/activate
