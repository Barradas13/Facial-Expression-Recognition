from fer_recognizer import FERModel
import cv2

model = FERModel(model_name="overall_best")
img = cv2.imread(r"C:\Users\felip\OneDrive\Pictures\Camera Roll\WIN_20261213_21_09_39_Pro.jpg")
print(model.recognize(img))  # Outputs: "smile" / "neutral" / "sad" / None