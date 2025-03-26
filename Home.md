Overview  
This project is a Intelligent-Nutritional-Calculation-System that integrates computer vision, machine learning, and serial communication to identify fruits, measure their weight, and calculate their nutritional values. It utilizes a TensorFlow Lite model for fruit recognition, an electronic weight sensor for weight measurement, and a nutritional database to provide real-time nutritional analysis.  

## Key Features  
- Fruit Recognition: Uses an AI model (TensorFlow Lite) to classify different fruits from live camera footage.  
- Weight Measurement: Reads weight data from an electronic sensor via serial communication.  
- Nutritional Calculation: Retrieves nutritional information from a database and scales it based on the fruit's weight.  
- Real-time Display: Overlays results on the camera feed using OpenCV.  

## System Components  
### 1. Computer Vision & AI  
- Loads a pre-trained TensorFlow Lite model** to classify fruits from live video input.  
- Captures images using OpenCV and preprocesses them for inference.  

### 2. Weight Sensor Module  
- Uses wiringSerial to communicate with an electronic weight sensor via a serial port.  
- Reads weight data in real-time for accurate nutrition calculation.  

### 3. Nutrition Database  
- Loads nutritional information from a CSV file.  
- Maps recognized fruits to their corresponding **protein, carbohydrates, fat, and calorie** values.  

### 4. UI & Visualization  
- Displays fruit name, weight, and nutritional information on-screen using OpenCV.  
- Allows real-time monitoring via a connected camera feed.  

## How It Works  
1. The camera captures a frame, which is processed and fed into the TensorFlow Lite model.  
2. The model predicts the fruit type based on its highest probability score.  
3. The weight sensor reads the actual weight of the fruit.  
4. The system fetches nutritional values from the database and scales them according to weight.  
5. The results (fruit name, weight, and nutrients) are displayed on the video feed.  


## Applications  
- Smart Kitchen Assistants: Helps users track food nutrition automatically.  
- Health & Diet Tracking: Useful for fitness and dietary management.  
- Food Industry & Research: Assists in nutritional analysis and meal planning.  

