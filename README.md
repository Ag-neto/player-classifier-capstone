# Celebrity & Football Player Classifier — Capstone Project

Deep learning image classifier that identifies celebrities and football players from face photos.

## Project Summary
- **Dataset:** [ares1123/celebrity_dataset](https://huggingface.co/datasets/ares1123/celebrity_dataset) (HuggingFace)
- **Task:** Multi-class image classification
- **Classes:** 23 celebrities / athletes
- **Model:** EfficientNet-B0 (transfer learning via `timm`)
- **UI:** Streamlit dashboard with Test-Time Augmentation (TTA)

## Classes
Cristiano Ronaldo, Lionel Messi, Neymar Jr., David Beckham, Michael Jordan, LeBron James, Stephen Curry, Serena Williams, Roger Federer, Novak Djokovic, Tiger Woods, Usain Bolt, Conor McGregor, Tom Brady, Neil deGrasse Tyson, Chris Messina, Christian Bale, Debra Messing, Ewan McGregor, Jordan Peele, Jordana Brewster, Michael B. Jordan, Rooney Mara

## Files
| File | Description |
|------|-------------|
| `app.py` | Streamlit dashboard |
| `Capstone_Football_Player_Classifier_Agnaldo_Neto.ipynb` | Training notebook |
| `celebrity_classifier_efficientnet_b0.pth` | Trained model weights |
| `class_names.json` | Class index mapping |
| `Capstone_Report_Agnaldo_Neto.docx` | Project report |
| `requirements.txt` | Python dependencies |

## Setup & Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

## Author
[Ag-neto](https://github.com/Ag-neto) — Fanshawe College, 2nd Semester
