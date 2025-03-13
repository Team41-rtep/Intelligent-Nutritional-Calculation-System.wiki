#include <iostream>
#include <opencv2/opencv.hpp>
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/model.h"
#include "tensorflow/lite/kernels/register.h"
#include <wiringSerial.h>
#include <fstream>
#include <sstream>
#include <map>
#include <string>

class WeightSensor {
public:
    WeightSensor(const std::string& device, int baudRate) {
        fd = serialOpen(device.c_str(), baudRate);
        if (fd == -1) {
            std::cerr << "Failed to open serial port." << std::endl;
            exit(1);
        }
    }

    ~WeightSensor() {
        serialClose(fd);
    }

    float readWeight() {
        std::string data;
        while (serialDataAvail(fd)) {
            char c = serialGetchar(fd);
            if (c == '\n') {
                break;
            }
            data += c;
        }
        return std::stof(data);  
    }

private:
    int fd;
};


struct Nutrition {
    float protein;
    float carbohydrates;
    float fat;
    float calories;
};

class NutritionDatabase {
public:
    NutritionDatabase(const std::string& filename) {
        std::ifstream file(filename);
        std::string line;
        while (std::getline(file, line)) {
            std::istringstream ss(line);
            std::string name;
            Nutrition nutrition;
            char comma;
            ss >> name >> comma
               >> nutrition.protein >> comma
               >> nutrition.carbohydrates >> comma
               >> nutrition.fat >> comma
               >> nutrition.calories;
            database[name] = nutrition;
        }
    }

    Nutrition getNutrition(const std::string& name) {
        return database[name];
    }

private:
    std::map<std::string, Nutrition> database;
};


struct TotalNutrition {
    float protein;
    float carbohydrates;
    float fat;
    float calories;
};

TotalNutrition calculateNutrition(const Nutrition& nutrition, float weight) {
    return {
        nutrition.protein * weight,
        nutrition.carbohydrates * weight,
        nutrition.fat * weight,
        nutrition.calories * weight
    };
}


void displayResult(cv::Mat& frame, const std::string& fruit, float weight, const TotalNutrition& nutrition) {
    std::string text = "Fruit: " + fruit + ", Weight: " + std::to_string(weight) + "g";
    cv::putText(frame, text, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 255, 0), 2);

    text = "Protein: " + std::to_string(nutrition.protein) + "g";
    cv::putText(frame, text, cv::Point(10, 70), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 255, 0), 2);

    text = "Carbohydrates: " + std::to_string(nutrition.carbohydrates) + "g";
    cv::putText(frame, text, cv::Point(10, 110), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 255, 0), 2);

    text = "Fat: " + std::to_string(nutrition.fat) + "g";
    cv::putText(frame, text, cv::Point(10, 150), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 255, 0), 2);

    text = "Calories: " + std::to_string(nutrition.calories) + "kcal";
    cv::putText(frame, text, cv::Point(10, 190), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 255, 0), 2);
}

int main() {
   
    std::unique_ptr<tflite::FlatBufferModel> model =
        tflite::FlatBufferModel::BuildFromFile("path/to/your/model.tflite");
    if (!model) {
        std::cerr << "Failed to load model." << std::endl;
        return -1;
    }

   
    tflite::ops::builtin::BuiltinOpResolver resolver;
    std::unique_ptr<tflite::Interpreter> interpreter;
    tflite::InterpreterBuilder(*model, resolver)(&interpreter);
    if (!interpreter) {
        std::cerr << "Failed to create interpreter." << std::endl;
        return -1;
    }

    
    if (interpreter->AllocateTensors() != kTfLiteOk) {
        std::cerr << "Failed to allocate tensors." << std::endl;
        return -1;
    }

    
    TfLiteTensor* input_tensor = interpreter->input_tensor(0);
    float* input_data = interpreter->typed_input_tensor<float>(0);

    
    cv::VideoCapture cap("/dev/video0");
    if (!cap.isOpened()) {
        std::cerr << "Failed to open camera." << std::endl;
        return -1;
    }

   
    WeightSensor weightSensor("/dev/ttyUSB0", 9600);

    
    NutritionDatabase database("fruits.csv");

    cv::Mat frame;
    while (true) {
        
        cap >> frame;
        if (frame.empty()) {
            std::cerr << "Failed to capture frame." << std::endl;
            break;
        }

        
        cv::Mat resized_frame;
        cv::resize(frame, resized_frame, cv::Size(input_tensor->dims->data[2], input_tensor->dims->data[1]));
        cv::Mat normalized_frame;
        resized_frame.convertTo(normalized_frame, CV_32F, 1.0 / 255.0);  // 归一化到 [0, 1]

        
        memcpy(input_data, normalized_frame.data, input_tensor->bytes);

        
        if (interpreter->Invoke() != kTfLiteOk) {
            std::cerr << "Failed to invoke interpreter." << std::endl;
            break;
        }

        
        TfLiteTensor* output_tensor = interpreter->output_tensor(0);
        float* output_data = interpreter->typed_output_tensor<float>(0);

        
        int num_classes = output_tensor->dims->data[1];

       
        int predicted_class = 0;
        float max_score = output_data[0];
        for (int i = 1; i < num_classes; ++i) {
            if (output_data[i] > max_score) {
                max_score = output_data[i];
                predicted_class = i;
            }
        }

        
        float weight = weightSensor.readWeight();

        
        std::string fruit_name = "apple";  
        Nutrition nutrition = database.getNutrition(fruit_name);

        
        TotalNutrition total_nutrition = calculateNutrition(nutrition, weight);

        
        displayResult(frame, fruit_name, weight, total_nutrition);

       
        cv::imshow("Frame", frame);

       
        if (cv::waitKey(1) == 'q') {
            break;
        }
    }

   
    cap.release();
    cv::destroyAllWindows();

    return 0;
}