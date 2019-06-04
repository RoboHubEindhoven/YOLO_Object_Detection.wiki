## Intro
This is the YOLO_Object_Detection wiki. You only look once (YOLO) object detection is a state-of-the-art, real-time object detection system which is based on a neural network. For tutorials on how to train and/or use the original YOLO object detection on which this and the ultralytics version is based on see the links below.

* [Original YOLO object detection (pjreddie)](https://pjreddie.com/darknet/yolo/)
* [Train custom data (ultralytics yolov3](https://github.com/ultralytics/yolov3/wiki/Train-Custom-Data)

## How does it work?
The complete explanation from the developers themselves can be [read here](https://pjreddie.com/media/files/papers/YOLOv3.pdf). A short summary can be found below.

From the [Pjreddie developers)](https://pjreddie.com/darknet/yolo/): "We apply a single neural network to the full image. This network divides the image into regions and predicts bounding boxes and probabilities for each region. These bounding boxes are weighted by the predicted probabilities. Our model has several advantages over classifier-based systems. It looks at the whole image at test time so its predictions are informed by global context in the image. It also makes predictions with a single network evaluation unlike systems like R-CNN which require thousands for a single image. This makes it extremely fast, more than 1000x faster than R-CNN and 100x faster than Fast R-CNN. See our [paper](https://pjreddie.com/media/files/papers/YOLOv3.pdf) for more details on the full system."


### From the [Pjreddie paper](https://pjreddie.com/media/files/papers/YOLOv3.pdf): 
**Boundingbox predictions**;

Our  system  predicts  boundingboxes using dimension clusters as anchor boxes.  The network predicts 4 coordinates for each bounding box,tx,ty,tw,th. If the cell is offset from the top left corner of the image by (cx,cy) and the bounding box prior has width and height pw,ph, then the predictions correspond to:

![Screenshot from 2019-06-04 13-09-59](https://user-images.githubusercontent.com/39261806/58874900-58a16a00-86ca-11e9-8d26-957a8eed2224.png)

**Figure 1.** _Bounding boxes with dimension priors and location prediction. We predict the width and height of the box as offsets from cluster centroids. We predict the center coordinates of the box relative to the location of filter application using a sigmoid function._

YOLOv3 predicts an objectness score for each boundingbox using logistic regression. This should be 1 if the boundingbox prior overlaps a ground truth object by more than any  other  bounding  box  prior.   If  the  bounding  box  prior is  not  the  best  but  does  overlap  a  ground  truth  object  by more than some threshold we ignore the prediction, following Faster R-CNN. We use the threshold of 0.5. Unlike R-CNN our system only assigns one bounding box prior for each ground truth object.  If a bounding box prior is not assigned to a ground truth object it incurs no loss for coordinate or class predictions, only objectness.

**Class predictions;**

Each box predicts the classes the bounding box may contain using multilabel classification. We do not use a soft maxas we have found it is unnecessary for good performance,instead we simply use independent logistic classifiers. During training we use binary cross-entropy loss for the class predictions. This formulation helps when we move to more complex domains like the [Open Images Dataset](https://github.com/openimages). In this dataset there are many overlapping labels (i.e. Woman and Person). Using a softmax imposes the assumption that each box has exactly one class which is often not the case. A multilabel approach better models the data.

### Custom version
This custom version is based on the [ultralytics yolov3](https://github.com/ultralytics/yolov3) which uses the same principle only not in c/cuda programming language, but in python.