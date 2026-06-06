import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import tensorflow as tf
import tensorflow_addons as tfa 
from tensorflow.keras import layers, Model
import numpy as np
import os
from PIL import Image
from pycocotools.coco import COCO

# Custom Dataset Generator for PASCAL VOC 2007
def create_voc_dataset(image_dir, annotation_file, batch_size=8):
    """
    Creates a tf.data.Dataset for PASCAL VOC 2007 using COCO-format JSON.
    Args:
        image_dir (str): Path to image folder (e.g., 'dataset/images/train2007/')
        annotation_file (str): Path to COCO JSON (e.g., 'dataset/annotations/pascal_train2007.json')
        batch_size (int): Batch size for training
    Returns:
        tf.data.Dataset: Dataset yielding (image, {'boxes': boxes, 'labels': labels})
    """
    coco = COCO(annotation_file)  # Load COCO JSON
    image_ids = list(coco.imgs.keys())  # Get image IDs

    def generator():
        """Generator function to yield images and annotations."""
        for img_id in image_ids:
            img_info = coco.loadImgs(img_id)[0]
            img_path = os.path.join(image_dir, img_info['file_name'])
            
            # Load and preprocess image
            image = Image.open(img_path).convert('RGB')
            image = np.array(image, dtype=np.float32)
            image = tf.image.resize(image, (256, 256))  # Resize to 256x256
            image = image / 255.0  # Normalize to [0, 1]
            image = (image - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]  # ImageNet normalization
            
            # Load annotations
            ann_ids = coco.getAnnIds(imgIds=img_id, iscrowd=False)
            anns = coco.loadAnns(ann_ids)
            boxes = []
            labels = []
            for ann in anns:
                if ann.get('ignore', 0) == 0:  # Skip 'ignore' annotations
                    bbox = ann['bbox']  # [x, y, w, h]
                    boxes.append(bbox)
                    labels.append(ann['category_id'])  # 1-20
            
            # Convert to tensors, handle empty annotations
            boxes = np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)
            labels = np.array(labels, dtype=np.int64) if labels else np.zeros((0,), dtype=np.int64)
            yield image, {'boxes': boxes, 'labels': labels}
    
    # Define dataset output signature
    output_signature = (
        tf.TensorSpec(shape=(256, 256, 3), dtype=tf.float32),
        {
            'boxes': tf.TensorSpec(shape=(None, 4), dtype=tf.float32),
            'labels': tf.TensorSpec(shape=(None,), dtype=tf.int64)
        }
    )
    
    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=output_signature
    )
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)

# CNN for Local Feature Extraction
class CNNFeatureExtractor(tf.keras.Model):
    def __init__(self):
        """
        Defines a CNN with two convolutional layers and max pooling for feature extraction.
        """
        super(CNNFeatureExtractor, self).__init__()
        self.conv1 = layers.Conv2D(64, kernel_size=3, padding='same', activation='relu')  # 3 to 64 feature maps
        self.pool1 = layers.MaxPooling2D(pool_size=2, strides=2)  # Downsample
        self.conv2 = layers.Conv2D(128, kernel_size=3, padding='same', activation='relu')  # 64 to 128 feature maps
        self.pool2 = layers.MaxPooling2D(pool_size=2, strides=2)  # Downsample
    
    def call(self, x):
        """
        Forward pass through CNN.
        Args:
            x: Input tensor [batch, H, W, 3]
        Returns:
            Tensor: Feature maps [batch, H/4, W/4, 128]
        """
        x = self.conv1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.pool2(x)
        return x

# Vision Transformer (ViT)
class VisionTransformer(tf.keras.Model):
    def __init__(self, in_channels, patch_size, d_model, num_heads, num_layers):
        """
        Args:
            in_channels (int): Input channels from CNN (128)
            patch_size (int): Size of image patches
            d_model (int): Embedding dimension
            num_heads (int): Number of attention heads
            num_layers (int): Number of transformer layers
        """
        super(VisionTransformer, self).__init__()
        self.patch_size = patch_size
        self.d_model = d_model
        self.patch_embed = layers.Conv2D(d_model, kernel_size=patch_size, strides=patch_size)  # Patch to embedding
        self.pos_embed = tf.Variable(tf.random.normal([1, 256, d_model]), trainable=True)  # Positional embeddings
        self.cls_token = tf.Variable(tf.random.normal([1, 1, d_model]), trainable=True)  # Class token
        self.transformer = tfa.layers.TransformerEncoder(
            num_heads=num_heads,
            intermediate_dim=d_model * 4,
            dropout=0.1
        )
        self.num_layers = num_layers
    
    def call(self, x):
        """
        Forward pass through ViT.
        Args:
            x: Feature maps [batch, H', W', in_channels]
        Returns:
            Tensor: Transformer output [batch, num_patches+1, d_model]
        """
        x = self.patch_embed(x)  # [batch, H'/patch_size, W'/patch_size, d_model]
        x = tf.transpose(tf.reshape(x, [tf.shape(x)[0], -1, self.d_model]), [0, 2, 1])  # [batch, num_patches, d_model]
        
        batch_size = tf.shape(x)[0]
        cls_tokens = tf.tile(self.cls_token, [batch_size, 1, 1])  # Expand cls token
        x = tf.concat([cls_tokens, x], axis=1)  # Prepend cls token
        
        x = x + self.pos_embed[:, :tf.shape(x)[1]]  # Add positional embeddings
        for _ in range(self.num_layers):
            x = self.transformer(x)  # Apply transformer layers
        return x

# DETR Model
class DETR(tf.keras.Model):
    def __init__(self, num_classes, d_model, num_queries):
        """
        Args:
            num_classes (int): Number of classes (20 for VOC 2007)
            d_model (int): Embedding dimension
            num_queries (int): Number of object queries
        """
        super(DETR, self).__init__()
        self.cnn = CNNFeatureExtractor()
        self.vit = VisionTransformer(in_channels=128, patch_size=16, d_model=d_model, num_heads=8, num_layers=6)
        self.query_embed = tf.Variable(tf.random.normal([1, num_queries, d_model]), trainable=True)
        self.class_head = layers.Dense(num_classes + 1)  # 20 classes + background
        self.bbox_head = layers.Dense(4, activation='sigmoid')  # Normalized [x, y, w, h]
    
    def call(self, x):
        """
        Forward pass through DETR.
        Args:
            x: Input images [batch, H, W, 3]
        Returns:
            dict: {'pred_logits': class probabilities, 'pred_boxes': bounding boxes}
        """
        x = self.cnn(x)  # Extract local features
        x = self.vit(x)  # Process with transformer
        batch_size = tf.shape(x)[0]
        queries = tf.tile(self.query_embed, [batch_size, 1, 1])  # Expand queries
        output = x[:, 1:]  # Exclude cls token
        
        class_logits = self.class_head(output)  # Class predictions
        bbox_preds = self.bbox_head(output)  # Bounding box predictions
        return {'pred_logits': class_logits, 'pred_boxes': bbox_preds}

# Simplified DETR Loss
def compute_detr_loss(y_pred, y_true):
    """
    Args:
        y_pred (dict): Model predictions ('pred_logits', 'pred_boxes')
        y_true (dict): Ground truth ('boxes', 'labels')
    Returns:
        Tensor: Combined classification and bounding box loss
    Note: Simplified; real DETR uses Hungarian matching.
    """
    class_loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)(
        y_true['labels'], y_pred['pred_logits']
    )
    bbox_loss = tf.keras.losses.MeanAbsoluteError()(
        y_true['boxes'], y_pred['pred_boxes']
    )
    return class_loss + bbox_loss

# Custom Training Step
@tf.function
def train_step(model, optimizer, images, targets):
    """
    Performs one training step.
    Args:
        model: DETR model
        optimizer: Optimizer instance
        images: Input images
        targets: Ground truth annotations
    Returns:
        Loss value
    """
    with tf.GradientTape() as tape:
        predictions = model(images, training=True)
        loss = compute_detr_loss(predictions, targets)
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    return loss

# Training Function
def train_model():
    """
    Trains the DETR model and saves it.
    """
    # Create dataset
    dataset = create_voc_dataset(
        image_dir='dataset/images/train2007',  # Update to your image folder
        annotation_file='dataset/annotations/pascal_train2007.json',
        batch_size=8
    )
    
    # Initialize model and optimizer
    model = DETR(num_classes=20, d_model=256, num_queries=100)
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
    
    # Training loop
    num_epochs = 50
    model_path = 'detr_model.tf'  # Path to save model
    for epoch in range(num_epochs):
        total_loss = 0.0
        num_batches = 0
        for images, targets in dataset:
            loss = train_step(model, optimizer, images, targets)
            total_loss += loss
            num_batches += 1
        avg_loss = total_loss / num_batches
        print(f'Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.4f}')
    
    # Save model
    model.save(model_path)
    print(f'Model saved to {model_path}')

# Inference Function
def load_and_predict(model_path, image_path, num_classes=20, d_model=256, num_queries=100):
    """
    Loads model and performs inference on a single image.
    Args:
        model_path: Path to saved model
        image_path: Path to input image
        num_classes, d_model, num_queries: Model parameters
    Returns:
        pred_logits: Class probabilities
        pred_boxes: Predicted bounding boxes
    """
    # Load model
    model = tf.keras.models.load_model(model_path, compile=False)
    
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    image = np.array(image, dtype=np.float32)
    image = tf.image.resize(image, (256, 256)) / 255.0
    image = (image - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    image = tf.expand_dims(image, 0)  # Add batch dimension
    
    # Inference
    predictions = model(image, training=False)
    pred_logits = tf.nn.softmax(predictions['pred_logits'], axis=-1)
    pred_boxes = predictions['pred_boxes']
    return pred_logits, pred_boxes

# Main execution
if __name__ == '__main__':
    train_model()