from fer_recognizer import FERModel
import cv2

model = FERModel(model_name="overall_best")
img = cv2.imread(r"sad.png")
cv2.imshow("sad", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
print(model.recognize(img))  # Outputs: "smile" / "neutral" / "sad" / None
print(model.recognize_with_details(img))