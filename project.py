{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 102,
   "metadata": {
    "colab": {
     "base_uri": "https://localhost:8080/"
    },
    "executionInfo": {
     "elapsed": 5249,
     "status": "ok",
     "timestamp": 1754306741280,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "qp3LaAVMPuBU",
    "outputId": "631a2a55-b67a-4289-8aa3-1fd1a9634082"
   },
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Num GPUs Available: 0\n"
     ]
    }
   ],
   "source": [
    "import tensorflow as tf\n",
    "print(\"Num GPUs Available:\", len(tf.config.list_physical_devices('GPU')))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 103,
   "metadata": {
    "colab": {
     "base_uri": "https://localhost:8080/",
     "height": 206
    },
    "executionInfo": {
     "elapsed": 132,
     "status": "ok",
     "timestamp": 1754306741408,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "ekgkh7zfJjgG",
    "outputId": "b71087cc-a93b-4827-8cac-94784ef97960"
   },
   "outputs": [
    {
     "data": {
      "text/html": [
       "<div>\n",
       "<style scoped>\n",
       "    .dataframe tbody tr th:only-of-type {\n",
       "        vertical-align: middle;\n",
       "    }\n",
       "\n",
       "    .dataframe tbody tr th {\n",
       "        vertical-align: top;\n",
       "    }\n",
       "\n",
       "    .dataframe thead th {\n",
       "        text-align: right;\n",
       "    }\n",
       "</style>\n",
       "<table border=\"1\" class=\"dataframe\">\n",
       "  <thead>\n",
       "    <tr style=\"text-align: right;\">\n",
       "      <th></th>\n",
       "      <th>Width</th>\n",
       "      <th>Height</th>\n",
       "      <th>Roi.X1</th>\n",
       "      <th>Roi.Y1</th>\n",
       "      <th>Roi.X2</th>\n",
       "      <th>Roi.Y2</th>\n",
       "      <th>ClassId</th>\n",
       "      <th>Path</th>\n",
       "    </tr>\n",
       "  </thead>\n",
       "  <tbody>\n",
       "    <tr>\n",
       "      <th>0</th>\n",
       "      <td>27</td>\n",
       "      <td>26</td>\n",
       "      <td>5</td>\n",
       "      <td>5</td>\n",
       "      <td>22</td>\n",
       "      <td>20</td>\n",
       "      <td>20</td>\n",
       "      <td>Train/20/00020_00000_00000.png</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>1</th>\n",
       "      <td>28</td>\n",
       "      <td>27</td>\n",
       "      <td>5</td>\n",
       "      <td>6</td>\n",
       "      <td>23</td>\n",
       "      <td>22</td>\n",
       "      <td>20</td>\n",
       "      <td>Train/20/00020_00000_00001.png</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>2</th>\n",
       "      <td>29</td>\n",
       "      <td>26</td>\n",
       "      <td>6</td>\n",
       "      <td>5</td>\n",
       "      <td>24</td>\n",
       "      <td>21</td>\n",
       "      <td>20</td>\n",
       "      <td>Train/20/00020_00000_00002.png</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>3</th>\n",
       "      <td>28</td>\n",
       "      <td>27</td>\n",
       "      <td>5</td>\n",
       "      <td>6</td>\n",
       "      <td>23</td>\n",
       "      <td>22</td>\n",
       "      <td>20</td>\n",
       "      <td>Train/20/00020_00000_00003.png</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>4</th>\n",
       "      <td>28</td>\n",
       "      <td>26</td>\n",
       "      <td>5</td>\n",
       "      <td>5</td>\n",
       "      <td>23</td>\n",
       "      <td>21</td>\n",
       "      <td>20</td>\n",
       "      <td>Train/20/00020_00000_00004.png</td>\n",
       "    </tr>\n",
       "  </tbody>\n",
       "</table>\n",
       "</div>"
      ],
      "text/plain": [
       "   Width  Height  Roi.X1  Roi.Y1  Roi.X2  Roi.Y2  ClassId  \\\n",
       "0     27      26       5       5      22      20       20   \n",
       "1     28      27       5       6      23      22       20   \n",
       "2     29      26       6       5      24      21       20   \n",
       "3     28      27       5       6      23      22       20   \n",
       "4     28      26       5       5      23      21       20   \n",
       "\n",
       "                             Path  \n",
       "0  Train/20/00020_00000_00000.png  \n",
       "1  Train/20/00020_00000_00001.png  \n",
       "2  Train/20/00020_00000_00002.png  \n",
       "3  Train/20/00020_00000_00003.png  \n",
       "4  Train/20/00020_00000_00004.png  "
      ]
     },
     "execution_count": 103,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "import pandas as pd\n",
    "data=pd.read_csv(\"Train.csv\")\n",
    "data.head()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 104,
   "metadata": {
    "executionInfo": {
     "elapsed": 70,
     "status": "ok",
     "timestamp": 1754306741479,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "2yWpI6WvQ-ML"
   },
   "outputs": [],
   "source": [
    "train_dir = \"Train\"\n",
    "test_csv = \"Test.csv\"\n",
    "test_images_dir = \"Test\""
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {
    "id": "G7mMcGjfQLtA"
   },
   "source": [
    "Load & Preprocess the Data"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 105,
   "metadata": {
    "executionInfo": {
     "elapsed": 9589,
     "status": "ok",
     "timestamp": 1754306751049,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "VjMMJco1QH-c"
   },
   "outputs": [],
   "source": [
    "import os\n",
    "import cv2\n",
    "import numpy as np\n",
    "from tensorflow.keras.utils import to_categorical\n",
    "\n",
    "image_size = 32\n",
    "num_classes = 43\n",
    "\n",
    "x_train = []\n",
    "y_train = []\n",
    "\n",
    "for class_id in range(num_classes):\n",
    "    class_folder = os.path.join(train_dir, str(class_id))\n",
    "    if not os.path.exists(class_folder):\n",
    "        continue\n",
    "    for img_name in os.listdir(class_folder):\n",
    "        img_path = os.path.join(class_folder, img_name)\n",
    "        image = cv2.imread(img_path)\n",
    "        image = cv2.resize(image, (image_size, image_size))\n",
    "        x_train.append(image)\n",
    "        y_train.append(class_id)\n",
    "\n",
    "x_train = np.array(x_train)\n",
    "y_train = to_categorical(np.array(y_train), num_classes)\n",
    "\n",
    "# Normalize\n",
    "x_train = x_train.astype('float32') / 255.0\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 106,
   "metadata": {
    "executionInfo": {
     "elapsed": 3956,
     "status": "ok",
     "timestamp": 1754306755028,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "i2A_SIiKRGIR"
   },
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Total samples in CSV: 39209\n",
      "✅ Loaded: (39209, 32, 32, 3) (39209, 43)\n"
     ]
    }
   ],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "import os\n",
    "import cv2\n",
    "from tensorflow.keras.utils import to_categorical\n",
    "\n",
    "# === Define paths ===\n",
    "train_csv = \"Train.csv\"       # path to CSV file\n",
    "image_size = 32\n",
    "num_classes = 43              # number of categories in your dataset\n",
    "\n",
    "# === Read CSV ===\n",
    "train_data = pd.read_csv(train_csv)\n",
    "print(\"Total samples in CSV:\", len(train_data))\n",
    "\n",
    "# === Load images ===\n",
    "x_train = []\n",
    "y_train = []\n",
    "\n",
    "for index, row in train_data.iterrows():\n",
    "    # Use the correct image path from CSV\n",
    "    img_path = row['Path'].replace(\"\\\\\", \"/\")\n",
    "\n",
    "    if not os.path.exists(img_path):\n",
    "        print(f\"❌ File not found: {img_path}\")\n",
    "        continue\n",
    "\n",
    "    image = cv2.imread(img_path)\n",
    "    if image is not None:\n",
    "        image = cv2.resize(image, (image_size, image_size))\n",
    "        x_train.append(image)\n",
    "        y_train.append(row['ClassId'])\n",
    "    else:\n",
    "        print(f\"⚠️ Could not read image: {img_path}\")\n",
    "\n",
    "# === Convert to NumPy arrays ===\n",
    "x_train = np.array(x_train, dtype='float32') / 255.0\n",
    "y_train = to_categorical(np.array(y_train), num_classes)\n",
    "\n",
    "print(\"✅ Loaded:\", x_train.shape, y_train.shape)\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 107,
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "x_test shape: (12630, 32, 32, 3)\n",
      "y_test shape: (12630, 43)\n"
     ]
    }
   ],
   "source": [
    "print(\"x_test shape:\", x_test.shape)\n",
    "print(\"y_test shape:\", y_test.shape)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {
    "id": "YhBUplG-RKuz"
   },
   "source": [
    "Load Test Data From CSV"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 108,
   "metadata": {
    "colab": {
     "base_uri": "https://localhost:8080/",
     "height": 206
    },
    "executionInfo": {
     "elapsed": 53,
     "status": "ok",
     "timestamp": 1754306755084,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "0e68dc5e",
    "outputId": "1f2e669b-c008-4a3e-dfb1-70b969f70a95"
   },
   "outputs": [
    {
     "data": {
      "text/html": [
       "<div>\n",
       "<style scoped>\n",
       "    .dataframe tbody tr th:only-of-type {\n",
       "        vertical-align: middle;\n",
       "    }\n",
       "\n",
       "    .dataframe tbody tr th {\n",
       "        vertical-align: top;\n",
       "    }\n",
       "\n",
       "    .dataframe thead th {\n",
       "        text-align: right;\n",
       "    }\n",
       "</style>\n",
       "<table border=\"1\" class=\"dataframe\">\n",
       "  <thead>\n",
       "    <tr style=\"text-align: right;\">\n",
       "      <th></th>\n",
       "      <th>Width</th>\n",
       "      <th>Height</th>\n",
       "      <th>Roi.X1</th>\n",
       "      <th>Roi.Y1</th>\n",
       "      <th>Roi.X2</th>\n",
       "      <th>Roi.Y2</th>\n",
       "      <th>ClassId</th>\n",
       "      <th>Path</th>\n",
       "    </tr>\n",
       "  </thead>\n",
       "  <tbody>\n",
       "    <tr>\n",
       "      <th>0</th>\n",
       "      <td>53</td>\n",
       "      <td>54</td>\n",
       "      <td>6</td>\n",
       "      <td>5</td>\n",
       "      <td>48</td>\n",
       "      <td>49</td>\n",
       "      <td>16</td>\n",
       "      <td>Test/00000.png</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>1</th>\n",
       "      <td>42</td>\n",
       "      <td>45</td>\n",
       "      <td>5</td>\n",
       "      <td>5</td>\n",
       "      <td>36</td>\n",
       "      <td>40</td>\n",
       "      <td>1</td>\n",
       "      <td>Test/00001.png</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>2</th>\n",
       "      <td>48</td>\n",
       "      <td>52</td>\n",
       "      <td>6</td>\n",
       "      <td>6</td>\n",
       "      <td>43</td>\n",
       "      <td>47</td>\n",
       "      <td>38</td>\n",
       "      <td>Test/00002.png</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>3</th>\n",
       "      <td>27</td>\n",
       "      <td>29</td>\n",
       "      <td>5</td>\n",
       "      <td>5</td>\n",
       "      <td>22</td>\n",
       "      <td>24</td>\n",
       "      <td>33</td>\n",
       "      <td>Test/00003.png</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>4</th>\n",
       "      <td>60</td>\n",
       "      <td>57</td>\n",
       "      <td>5</td>\n",
       "      <td>5</td>\n",
       "      <td>55</td>\n",
       "      <td>52</td>\n",
       "      <td>11</td>\n",
       "      <td>Test/00004.png</td>\n",
       "    </tr>\n",
       "  </tbody>\n",
       "</table>\n",
       "</div>"
      ],
      "text/plain": [
       "   Width  Height  Roi.X1  Roi.Y1  Roi.X2  Roi.Y2  ClassId            Path\n",
       "0     53      54       6       5      48      49       16  Test/00000.png\n",
       "1     42      45       5       5      36      40        1  Test/00001.png\n",
       "2     48      52       6       6      43      47       38  Test/00002.png\n",
       "3     27      29       5       5      22      24       33  Test/00003.png\n",
       "4     60      57       5       5      55      52       11  Test/00004.png"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "text/html": [
       "<div>\n",
       "<style scoped>\n",
       "    .dataframe tbody tr th:only-of-type {\n",
       "        vertical-align: middle;\n",
       "    }\n",
       "\n",
       "    .dataframe tbody tr th {\n",
       "        vertical-align: top;\n",
       "    }\n",
       "\n",
       "    .dataframe thead th {\n",
       "        text-align: right;\n",
       "    }\n",
       "</style>\n",
       "<table border=\"1\" class=\"dataframe\">\n",
       "  <thead>\n",
       "    <tr style=\"text-align: right;\">\n",
       "      <th></th>\n",
       "      <th>Width</th>\n",
       "      <th>Height</th>\n",
       "      <th>Roi.X1</th>\n",
       "      <th>Roi.Y1</th>\n",
       "      <th>Roi.X2</th>\n",
       "      <th>Roi.Y2</th>\n",
       "      <th>ClassId</th>\n",
       "      <th>Path</th>\n",
       "    </tr>\n",
       "  </thead>\n",
       "  <tbody>\n",
       "    <tr>\n",
       "      <th>12625</th>\n",
       "      <td>42</td>\n",
       "      <td>41</td>\n",
       "      <td>5</td>\n",
       "      <td>6</td>\n",
       "      <td>37</td>\n",
       "      <td>36</td>\n",
       "      <td>12</td>\n",
       "      <td>Test/12625.png</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>12626</th>\n",
       "      <td>50</td>\n",
       "      <td>51</td>\n",
       "      <td>6</td>\n",
       "      <td>5</td>\n",
       "      <td>45</td>\n",
       "      <td>46</td>\n",
       "      <td>33</td>\n",
       "      <td>Test/12626.png</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>12627</th>\n",
       "      <td>29</td>\n",
       "      <td>29</td>\n",
       "      <td>6</td>\n",
       "      <td>6</td>\n",
       "      <td>24</td>\n",
       "      <td>24</td>\n",
       "      <td>6</td>\n",
       "      <td>Test/12627.png</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>12628</th>\n",
       "      <td>48</td>\n",
       "      <td>49</td>\n",
       "      <td>5</td>\n",
       "      <td>6</td>\n",
       "      <td>43</td>\n",
       "      <td>44</td>\n",
       "      <td>7</td>\n",
       "      <td>Test/12628.png</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>12629</th>\n",
       "      <td>32</td>\n",
       "      <td>31</td>\n",
       "      <td>6</td>\n",
       "      <td>5</td>\n",
       "      <td>27</td>\n",
       "      <td>26</td>\n",
       "      <td>10</td>\n",
       "      <td>Test/12629.png</td>\n",
       "    </tr>\n",
       "  </tbody>\n",
       "</table>\n",
       "</div>"
      ],
      "text/plain": [
       "       Width  Height  Roi.X1  Roi.Y1  Roi.X2  Roi.Y2  ClassId            Path\n",
       "12625     42      41       5       6      37      36       12  Test/12625.png\n",
       "12626     50      51       6       5      45      46       33  Test/12626.png\n",
       "12627     29      29       6       6      24      24        6  Test/12627.png\n",
       "12628     48      49       5       6      43      44        7  Test/12628.png\n",
       "12629     32      31       6       5      27      26       10  Test/12629.png"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "display(test_data.head())\n",
    "display(test_data.tail())"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 109,
   "metadata": {
    "executionInfo": {
     "elapsed": 207,
     "status": "ok",
     "timestamp": 1754306755286,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "8NcjRGzsWpq9"
   },
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Found 39209 images belonging to 43 classes.\n"
     ]
    }
   ],
   "source": [
    "from tensorflow.keras.preprocessing.image import ImageDataGenerator\n",
    "\n",
    "train_dir = \"Train\"  # change this to your train folder\n",
    "image_size = (32, 32)\n",
    "batch_size = 32\n",
    "\n",
    "datagen = ImageDataGenerator(\n",
    "    rescale=1./255,\n",
    "    rotation_range=10,\n",
    "    zoom_range=0.1,\n",
    "    width_shift_range=0.1,\n",
    "    height_shift_range=0.1\n",
    ")\n",
    "\n",
    "train_generator = datagen.flow_from_directory(\n",
    "    train_dir,\n",
    "    target_size=image_size,\n",
    "    batch_size=batch_size,\n",
    "    class_mode='categorical'\n",
    ")\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {
    "id": "60Cm8GqVWsRO"
   },
   "source": [
    "Build & Train the CNN model"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 110,
   "metadata": {
    "colab": {
     "base_uri": "https://localhost:8080/",
     "height": 481
    },
    "executionInfo": {
     "elapsed": 92,
     "status": "ok",
     "timestamp": 1754308093803,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "47d0b36c",
    "outputId": "56af8154-cbbe-41bb-90e2-ef83bb1c100a",
    "scrolled": true
   },
   "outputs": [
    {
     "data": {
      "text/html": [
       "<pre style=\"white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace\"><span style=\"font-weight: bold\">Model: \"functional_4\"</span>\n",
       "</pre>\n"
      ],
      "text/plain": [
       "\u001b[1mModel: \"functional_4\"\u001b[0m\n"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "text/html": [
       "<pre style=\"white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace\">┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┓\n",
       "┃<span style=\"font-weight: bold\"> Layer (type)                         </span>┃<span style=\"font-weight: bold\"> Output Shape                </span>┃<span style=\"font-weight: bold\">         Param # </span>┃\n",
       "┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━┩\n",
       "│ input_layer_5 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">InputLayer</span>)           │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">32</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">32</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">3</span>)           │               <span style=\"color: #00af00; text-decoration-color: #00af00\">0</span> │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ conv2d_12 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">Conv2D</span>)                   │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">30</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">30</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">32</span>)          │             <span style=\"color: #00af00; text-decoration-color: #00af00\">896</span> │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ max_pooling2d_12 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">MaxPooling2D</span>)      │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">15</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">15</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">32</span>)          │               <span style=\"color: #00af00; text-decoration-color: #00af00\">0</span> │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ conv2d_13 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">Conv2D</span>)                   │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">13</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">13</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">64</span>)          │          <span style=\"color: #00af00; text-decoration-color: #00af00\">18,496</span> │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ max_pooling2d_13 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">MaxPooling2D</span>)      │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">6</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">6</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">64</span>)            │               <span style=\"color: #00af00; text-decoration-color: #00af00\">0</span> │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ conv2d_14 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">Conv2D</span>)                   │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">4</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">4</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">128</span>)           │          <span style=\"color: #00af00; text-decoration-color: #00af00\">73,856</span> │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ max_pooling2d_14 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">MaxPooling2D</span>)      │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">2</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">2</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">128</span>)           │               <span style=\"color: #00af00; text-decoration-color: #00af00\">0</span> │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ flatten_4 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">Flatten</span>)                  │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">512</span>)                 │               <span style=\"color: #00af00; text-decoration-color: #00af00\">0</span> │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ dense_8 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">Dense</span>)                      │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">128</span>)                 │          <span style=\"color: #00af00; text-decoration-color: #00af00\">65,664</span> │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ dropout_4 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">Dropout</span>)                  │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">128</span>)                 │               <span style=\"color: #00af00; text-decoration-color: #00af00\">0</span> │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ dense_9 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">Dense</span>)                      │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">43</span>)                  │           <span style=\"color: #00af00; text-decoration-color: #00af00\">5,547</span> │\n",
       "└──────────────────────────────────────┴─────────────────────────────┴─────────────────┘\n",
       "</pre>\n"
      ],
      "text/plain": [
       "┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┓\n",
       "┃\u001b[1m \u001b[0m\u001b[1mLayer (type)                        \u001b[0m\u001b[1m \u001b[0m┃\u001b[1m \u001b[0m\u001b[1mOutput Shape               \u001b[0m\u001b[1m \u001b[0m┃\u001b[1m \u001b[0m\u001b[1m        Param #\u001b[0m\u001b[1m \u001b[0m┃\n",
       "┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━┩\n",
       "│ input_layer_5 (\u001b[38;5;33mInputLayer\u001b[0m)           │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m32\u001b[0m, \u001b[38;5;34m32\u001b[0m, \u001b[38;5;34m3\u001b[0m)           │               \u001b[38;5;34m0\u001b[0m │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ conv2d_12 (\u001b[38;5;33mConv2D\u001b[0m)                   │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m30\u001b[0m, \u001b[38;5;34m30\u001b[0m, \u001b[38;5;34m32\u001b[0m)          │             \u001b[38;5;34m896\u001b[0m │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ max_pooling2d_12 (\u001b[38;5;33mMaxPooling2D\u001b[0m)      │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m15\u001b[0m, \u001b[38;5;34m15\u001b[0m, \u001b[38;5;34m32\u001b[0m)          │               \u001b[38;5;34m0\u001b[0m │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ conv2d_13 (\u001b[38;5;33mConv2D\u001b[0m)                   │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m13\u001b[0m, \u001b[38;5;34m13\u001b[0m, \u001b[38;5;34m64\u001b[0m)          │          \u001b[38;5;34m18,496\u001b[0m │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ max_pooling2d_13 (\u001b[38;5;33mMaxPooling2D\u001b[0m)      │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m6\u001b[0m, \u001b[38;5;34m6\u001b[0m, \u001b[38;5;34m64\u001b[0m)            │               \u001b[38;5;34m0\u001b[0m │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ conv2d_14 (\u001b[38;5;33mConv2D\u001b[0m)                   │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m4\u001b[0m, \u001b[38;5;34m4\u001b[0m, \u001b[38;5;34m128\u001b[0m)           │          \u001b[38;5;34m73,856\u001b[0m │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ max_pooling2d_14 (\u001b[38;5;33mMaxPooling2D\u001b[0m)      │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m2\u001b[0m, \u001b[38;5;34m2\u001b[0m, \u001b[38;5;34m128\u001b[0m)           │               \u001b[38;5;34m0\u001b[0m │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ flatten_4 (\u001b[38;5;33mFlatten\u001b[0m)                  │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m512\u001b[0m)                 │               \u001b[38;5;34m0\u001b[0m │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ dense_8 (\u001b[38;5;33mDense\u001b[0m)                      │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m128\u001b[0m)                 │          \u001b[38;5;34m65,664\u001b[0m │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ dropout_4 (\u001b[38;5;33mDropout\u001b[0m)                  │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m128\u001b[0m)                 │               \u001b[38;5;34m0\u001b[0m │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ dense_9 (\u001b[38;5;33mDense\u001b[0m)                      │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m43\u001b[0m)                  │           \u001b[38;5;34m5,547\u001b[0m │\n",
       "└──────────────────────────────────────┴─────────────────────────────┴─────────────────┘\n"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "text/html": [
       "<pre style=\"white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace\"><span style=\"font-weight: bold\"> Total params: </span><span style=\"color: #00af00; text-decoration-color: #00af00\">164,459</span> (642.42 KB)\n",
       "</pre>\n"
      ],
      "text/plain": [
       "\u001b[1m Total params: \u001b[0m\u001b[38;5;34m164,459\u001b[0m (642.42 KB)\n"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "text/html": [
       "<pre style=\"white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace\"><span style=\"font-weight: bold\"> Trainable params: </span><span style=\"color: #00af00; text-decoration-color: #00af00\">164,459</span> (642.42 KB)\n",
       "</pre>\n"
      ],
      "text/plain": [
       "\u001b[1m Trainable params: \u001b[0m\u001b[38;5;34m164,459\u001b[0m (642.42 KB)\n"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "text/html": [
       "<pre style=\"white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace\"><span style=\"font-weight: bold\"> Non-trainable params: </span><span style=\"color: #00af00; text-decoration-color: #00af00\">0</span> (0.00 B)\n",
       "</pre>\n"
      ],
      "text/plain": [
       "\u001b[1m Non-trainable params: \u001b[0m\u001b[38;5;34m0\u001b[0m (0.00 B)\n"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "from tensorflow.keras.models import Sequential\n",
    "from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout, Input\n",
    "from tensorflow.keras.models import Model\n",
    "\n",
    "image_size = 32\n",
    "num_classes = 43\n",
    "\n",
    "input_tensor = Input(shape=(image_size, image_size, 3))\n",
    "\n",
    "x = Conv2D(32, (3, 3), activation='relu')(input_tensor)\n",
    "x = MaxPooling2D((2, 2))(x)\n",
    "x = Conv2D(64, (3, 3), activation='relu')(x)\n",
    "x = MaxPooling2D((2, 2))(x)\n",
    "x = Conv2D(128, (3, 3), activation='relu')(x)\n",
    "x = MaxPooling2D((2, 2))(x)\n",
    "x = Flatten()(x)\n",
    "x = Dense(128, activation='relu')(x)\n",
    "x = Dropout(0.5)(x)\n",
    "output_tensor = Dense(num_classes, activation='softmax')(x)\n",
    "\n",
    "model = Model(inputs=input_tensor, outputs=output_tensor)\n",
    "\n",
    "model.compile(optimizer='adam',\n",
    "              loss='categorical_crossentropy',\n",
    "              metrics=['accuracy'])\n",
    "\n",
    "model.summary()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 111,
   "metadata": {
    "colab": {
     "base_uri": "https://localhost:8080/"
    },
    "executionInfo": {
     "elapsed": 746,
     "status": "ok",
     "timestamp": 1754306756201,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "fd5f703d",
    "outputId": "798e3ff5-dcff-43e2-99fa-8cb093ce4125"
   },
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Training data shape: (31367, 32, 32, 3)\n",
      "Validation data shape: (7842, 32, 32, 3)\n"
     ]
    }
   ],
   "source": [
    "from sklearn.model_selection import train_test_split\n",
    "\n",
    "X_train, X_val, Y_train, Y_val = train_test_split(x_train, y_train, test_size=0.2, random_state=42)\n",
    "\n",
    "print(\"Training data shape:\", X_train.shape)\n",
    "print(\"Validation data shape:\", X_val.shape)\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 112,
   "metadata": {
    "colab": {
     "base_uri": "https://localhost:8080/"
    },
    "executionInfo": {
     "elapsed": 1156650,
     "status": "ok",
     "timestamp": 1754307912853,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "hQLnXYZCWroe",
    "outputId": "f88c41e1-daa5-46b6-82ca-fd174b74cd3e"
   },
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Epoch 1/15\n",
      "\u001b[1m491/491\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m7s\u001b[0m 11ms/step - accuracy: 0.3990 - loss: 2.1492 - val_accuracy: 0.7832 - val_loss: 0.7258\n",
      "Epoch 2/15\n",
      "\u001b[1m491/491\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m5s\u001b[0m 10ms/step - accuracy: 0.8113 - loss: 0.6107 - val_accuracy: 0.9554 - val_loss: 0.2137\n",
      "Epoch 3/15\n",
      "\u001b[1m491/491\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m5s\u001b[0m 11ms/step - accuracy: 0.9060 - loss: 0.3072 - val_accuracy: 0.9723 - val_loss: 0.1102\n",
      "Epoch 4/15\n",
      "\u001b[1m491/491\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m5s\u001b[0m 10ms/step - accuracy: 0.9361 - loss: 0.2109 - val_accuracy: 0.9820 - val_loss: 0.0735\n",
      "Epoch 5/15\n",
      "\u001b[1m491/491\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m5s\u001b[0m 10ms/step - accuracy: 0.9514 - loss: 0.1584 - val_accuracy: 0.9848 - val_loss: 0.0554\n",
      "Epoch 6/15\n",
      "\u001b[1m491/491\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m5s\u001b[0m 10ms/step - accuracy: 0.9615 - loss: 0.1273 - val_accuracy: 0.9895 - val_loss: 0.0391\n",
      "Epoch 7/15\n",
      "\u001b[1m491/491\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m5s\u001b[0m 10ms/step - accuracy: 0.9672 - loss: 0.1042 - val_accuracy: 0.9860 - val_loss: 0.0471\n",
      "Epoch 8/15\n",
      "\u001b[1m491/491\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m5s\u001b[0m 10ms/step - accuracy: 0.9752 - loss: 0.0826 - val_accuracy: 0.9923 - val_loss: 0.0297\n",
      "Epoch 9/15\n",
      "\u001b[1m491/491\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m5s\u001b[0m 10ms/step - accuracy: 0.9772 - loss: 0.0714 - val_accuracy: 0.9912 - val_loss: 0.0299\n",
      "Epoch 10/15\n",
      "\u001b[1m491/491\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m5s\u001b[0m 10ms/step - accuracy: 0.9803 - loss: 0.0641 - val_accuracy: 0.9920 - val_loss: 0.0250\n",
      "Epoch 11/15\n",
      "\u001b[1m491/491\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m5s\u001b[0m 10ms/step - accuracy: 0.9813 - loss: 0.0611 - val_accuracy: 0.9940 - val_loss: 0.0208\n",
      "Epoch 12/15\n",
      "\u001b[1m491/491\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m5s\u001b[0m 10ms/step - accuracy: 0.9822 - loss: 0.0555 - val_accuracy: 0.9929 - val_loss: 0.0235\n",
      "Epoch 13/15\n",
      "\u001b[1m491/491\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m5s\u001b[0m 10ms/step - accuracy: 0.9853 - loss: 0.0469 - val_accuracy: 0.9936 - val_loss: 0.0232\n",
      "Epoch 14/15\n",
      "\u001b[1m491/491\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m5s\u001b[0m 10ms/step - accuracy: 0.9872 - loss: 0.0412 - val_accuracy: 0.9954 - val_loss: 0.0190\n",
      "Epoch 15/15\n",
      "\u001b[1m491/491\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m5s\u001b[0m 10ms/step - accuracy: 0.9878 - loss: 0.0384 - val_accuracy: 0.9944 - val_loss: 0.0218\n"
     ]
    }
   ],
   "source": [
    "# Step 4: Train the CNN model\n",
    "history = model.fit(\n",
    "    X_train, Y_train,\n",
    "    batch_size=64,\n",
    "    epochs=15,\n",
    "    validation_data=(X_val, Y_val),\n",
    "    shuffle=True\n",
    ")\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {
    "id": "e5Hq3ZHrjMIz"
   },
   "source": [
    "Plot Training and Validation Accuracy & Loss"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 113,
   "metadata": {
    "colab": {
     "base_uri": "https://localhost:8080/",
     "height": 507
    },
    "executionInfo": {
     "elapsed": 431,
     "status": "ok",
     "timestamp": 1754308373754,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "_ZJ8zWfYjNNw",
    "outputId": "65672675-ccf2-41fc-ff21-53836e152198"
   },
   "outputs": [
    {
     "data": {
      "image/png": "iVBORw0KGgoAAAANSUhEUgAABKUAAAHqCAYAAADVi/1VAAAAOnRFWHRTb2Z0d2FyZQBNYXRwbG90bGliIHZlcnNpb24zLjEwLjMsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvZiW1igAAAAlwSFlzAAAPYQAAD2EBqD+naQAApVlJREFUeJzs3QeYVOXZxvF7e2NZel860kRAVIIalVhQEbuxRDEa9bPFgrF3TSQxscReEmNJVBJ7byhiQVEQG0XqsvS+C8v2ne963plZZhuwuDtnyv93Xcc5c6a9O7uyZ+953udN8Pl8PgEAAAAAAABhlBjOFwMAAAAAAAAMoRQAAAAAAADCjlAKAAAAAAAAYUcoBQAAAAAAgLAjlAIAAAAAAEDYEUoBAAAAAAAg7AilAAAAAAAAEHaEUgAAAAAAAAg7QikAAAAAAACEHaEUgIiQkJCgW265pdGPW7JkiXvsk08+2SzjAgAAiBecjwEIN0IpANXsRMJOKGz79NNP69zu8/mUm5vrbj/qqKMUrd566y33NXTp0kVVVVVeDwcAACAuzsemTJnixv3CCy94PRQAEYJQCkAd6enpevbZZ+sc//jjj7Vs2TKlpaUpmv3nP/9Rz549tXLlSn344YdeDwcAACDuzscAwBBKAajjyCOP1P/+9z9VVFTUOG4nRiNGjFCnTp0UrYqKivTqq69qwoQJGj58uAuoInmsAAAgPsXy+RgABBFKAajj1FNP1fr16/X+++9XHysrK3Ol1qeddlqDAcoVV1zhysntk7v+/fvrb3/7mysxD1VaWqrLL79c7du3V3Z2to4++mj3aV99li9frrPPPlsdO3Z0zzl48GA98cQTP+tre/nll1VcXKyTTjpJp5xyil566SWVlJTUuZ8ds54Ku+22m/uksnPnzjr++OO1cOHC6vvY1L+///3vGjJkiLuPfU2HH364vv766x32V6jds8H27djs2bPde9y6dWvtv//+7rbvvvtOv/3tb9W7d2/3OnYSau+LfY/qe89+97vfuamJ9p716tVLF1xwgfv+LVq0yL3GPffcU+dxn3/+ubvtueee+xnvLgAAaCqxfD62I3bOYudqbdq0UWZmpn7xi1/ozTffrHO/+++/343H7mPnTnvttVeN6rLNmzfrsssucxXyNvYOHTro0EMP1cyZM5t1/AB2XnIj7gsgTtgv7lGjRrmA4ogjjnDH3n77bRUUFLgg57777qtxfzvRsZOZjz76yAUiw4YN07vvvqsrr7zSnciEhiDnnHOO/v3vf7uTqX333ddNnxs7dmydMaxevdqdgFhQcvHFF7uTJhuDPX9hYaE7wdgVVhk1evRoF+zY13LNNdfo9ddfdyc+QZWVla5Hw+TJk919Lr30UndSYyeFP/zwg/r06ePuZ2OxwMneI/u67JPMTz75RF988YU7KdoVNo5+/frpjjvuqD6BtNe1k7OzzjrLjfvHH3/UY4895i7ttew9MitWrNA+++yjTZs26bzzztOAAQPc+28nr1u3bnWh1n777efeAzsRrf2+2EnpMcccs0vjBgAATSuWz8e2x17TxmTnLpdcconatm2rp556yn1tdk5z3HHHufs9/vjj7vYTTzzRnavZB4r2Qd6XX35ZHdqdf/757jE29kGDBrmQz/p0zZkzR3vuuWeTjx3ALvABQMC//vUvS0F8X331le+BBx7wZWdn+7Zu3epuO+mkk3yjR492+z169PCNHTu2+nGvvPKKe9wf//jHGs934okn+hISEnwLFixw12fNmuXud+GFF9a432mnneaO33zzzdXHfve73/k6d+7sW7duXY37nnLKKb6cnJzqcS1evNg91sa+I6tXr/YlJyf7Hn/88epj++67r++YY46pcb8nnnjCPefdd99d5zmqqqrc5Ycffujuc8kllzR4n+2NrfbXa/t27NRTT61z3+DXGuq5555z9586dWr1sfHjx/sSExPd96+hMT366KPucXPmzKm+rayszNeuXTvfmWeeWedxAAAgvGL5fOyjjz5y9/vf//7X4H0uu+wyd59PPvmk+tjmzZt9vXr18vXs2dNXWVnpjtn52+DBg7f7ejbGiy66aLv3AeAtpu8BqNevf/1rN83tjTfecFVCdtlQqbitZpeUlOQ+rQpl5eOWv9gnasH7mdr3q/0pmz3mxRdf1Lhx49z+unXrqrcxY8a4Twh3pez6+eefV2Jiok444YQapfE2vo0bN1Yfs9du166dfv/739d5jmBVkt3H9m+++eYG77Mr7BO92jIyMqr37VNAex/sU0sTfB9sKuErr7zi3rP6qrSCY7Lvq00BDO2lZZ+i2nOefvrpuzxuAADQ9GLxfGxHbHxW+R1sY2BatGjhqsCtNYK1OjCtWrVyUw6/+uqrBp/L7mOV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p/htjAAAAAAAAADPEEoBAAAAAAAg7AilAAAAAAAAEHZx11MKAAAAAIB4UVVVpbKyMq+HgRiTkpKipKSkn/08hFIAAAAAAMQgC6MWL17sgimgqbVq1UqdOnX6WYvBEEoBAAAAABBjfD6fVq5c6apZcnNzlZhI9x403c/W1q1btWbNGne9c+fOu/xchFIAAAAAAMSYiooKFxx06dJFmZmZXg8HMSYjI8NdWjDVoUOHXZ7KR1QKAAAAAECMqaysdJepqaleDwUxKjMQdpaXl+/yc3gaSk2dOlXjxo1zya3NQXzllVd2+JgpU6Zozz33VFpamvr27asnn3wyLGMFAAAAACDa/Jx+P0Bz/2x5GkoVFRVp6NChevDBB3fq/tagbezYsRo9erRmzZqlyy67TOecc47efffdZh8rAAAAAAAAmo6nPaWOOOIIt+2sRx55RL169dJdd93lrg8cOFCffvqp7rnnHo0ZM6YZRwoAAAAAAKJRz549XVGLbYgsUdVTatq0aTrkkENqHLMwyo4DAAAAAIDong62ve2WW27Zpef96quvdN555/2ssR100EGEWs0gqlbfW7VqlTp27FjjmF0vLCxUcXFxdff3UKWlpW4LsvsCAAAAAIDIsnLlyur9SZMm6aabbtK8efOqj7Vo0aJ63+fzuWbuyck7jjXat2/fDKNF3FVK7YqJEycqJyenesvNzfV6SAAAAAAAoJZOnTpVb/b3u1VHBa/PnTtX2dnZevvttzVixAi3+Jm181m4cKGOOeYYV7BiodXee++tDz74oM70vXvvvbf6uj3vP/7xDx133HFuBbl+/frptdde+1ljf/HFFzV48GA3Lnu9YNuhoIceesi9Tnp6uhvriSeeWH3bCy+8oCFDhrhCm7Zt27oZYtaDOx5EVaWU/SCuXr26xjG73rJly3qrpMy1116rCRMm1KiUIpgCAGA7qiqlihKpolQqL9627y6DW6lUWSYlJElJKVJisn9z+ylSUuC627djSSH7te5rt7EyUFxbXViiWfmb1CItWfv1bef1cAAgJlllUXF5pSevnZGS1GSrAF5zzTX629/+pt69e6t169bKz8/XkUceqT/96U8uEHr66ac1btw4V2HVvXv3Bp/n1ltv1Z133qm//vWvuv/++/Wb3/xGeXl5atOmTaPHNGPGDP3617920wtPPvlkff7557rwwgtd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lYo3brstKVXqdYA/iNrtcCmnq5cjRTOoqvJpXZFVMPlDpdWbS+qtdNq4tXynn7NlerI65aSrY8vglqZOLdPVoWW6u+yck07wBABQTmaKstOTtbmkQss2blW/jtleDwkAEEZHHXWUC5CsEuiGG26oPr5lyxb973//01//+letX79eF198saZOnaqNGzeqT58+uu6663Tqqac2+Ly1p+/Nnz/fBWDTp09X79699fe//73OY66++mo3Dc8CMguafvOb3+imm25SSkqKG9+tt97q7hf8G8ZCs9/+9rd1pu99//33uvTSSzVt2jRlZma60O3uu+9WixYt3O32GKt42n///XXXXXeprKxMp5xyipt6aK+1K5YuXarf//73mjx5shITE3X44Yfr/vvvV8eOHd3tVm1m78XXX3/txtuvXz89+uijLvTLy8tz7++nn37qxmLvnb3vRx55pJoDoRT8Clf4p+RZNdTiqVJl2bbbrB+UBVBWDdXnV1IaJ4jRzKbJWcPwuasKXdPwNbUqndZuLlXF9po4hUhNTnShkoVMwcDJHzb5Q6fgMT7pBgA0plpq9spC12uQUAoAmrgdS7lHPftSMndqVk1ycrLGjx/vQp/rr7++OvCxQKqystIFTxZQjRgxwoVGLVu21JtvvqkzzjjDhVP77LPPDl+jqqpKxx9/vAtovvzySxUUFNTbayo7O9uNo0uXLi5YOvfcc92xq666SieffLJ++OEHN83wgw8+cPfPycmp8xxFRUUaM2aMRo0a5aYQrlmzRuecc44Lfey5gz766CN17tzZXS5YsMA9v/XEstdsLPv6jjnmGBd6ffzxx6qoqNBFF13knnPKlCnuPhawDR8+XA8//LCSkpLcFMRgAGb3tTDKQj+b8jh79uzqAK05EErF8z9Iq3/YFkSt+Kbm7W16B6blHSnljpSS+FGJRpu2lmnOys0ugJqzslBzV23WvFWbVVpRtd3HJSZI7Vqk1alscvs5267nZKRQ3QQAaFLdWmf4Q6kN9JUCgCZlgdQdXbx57etWSKk719Pp7LPPdpU5FqhYw/JgFZJVGFnwY9sf/vCH6vtbRdC7776r//73vzsVSlmINHfuXPcYC5zMHXfcoSOOOKLG/UIrtaxayF7z+eefd6FURkaGC2osRNvedL1nn31WJSUlevrpp6t7Wj3wwAOud9Zf/vKX6sol60Fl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AESmRpc2/e1vf9MBBxzgVuCzKXtm1qxZ6tixo5555pnmGCPqUVnl07JAj4QebQmlAAAAasttk6FVhSXug7xhua28Hg4AAPi5oVTXrl313Xff6T//+Y++/fZbZWRk6KyzztKpp56qlJSUxj4ddtHKgmKVV/qUmpSoji39nwICAACg5gp8Xy3ZSLNzAAAi1C41gcrKytJ5553X9KPBTlu63n9y1a1NhpISE7weDgAAQMTpFlyBL9CHEwAARJZd7kxuK+0tXbpUZWU1G0ceffTRTTEu7MDSQD8pmpwDAABsfwW+YMsDAAAQ5aHUokWLdNxxx+n7779XQkJC9RK7tm8qKyubfpSoI49QCgAAYLuCi8EEF4cBAABRvvrepZdeql69emnNmjXKzMzUjz/+qKlTp2qvvfbSlClTmmeUqINKKQAAok9+fr6WLVtWfX369Om67LLL9Nhjj3k6rlgPpZZvKnaLxAAAgCgPpaZNm6bbbrtN7dq1U2Jiotv2339/TZw4UZdccknzjBJ1BD/xI5QCACB6nHbaafroo4/c/qpVq3TooYe6YOr6669351doWp1apis5McEtDrO6sMTr4QAAgJ8bStn0vOzsbLdvwdSKFSvcfo8ePTRv3rzGPh12UV6g0XmPtlleDwUAAOykH374Qfvss4/b/+9//6vdd99dn3/+uVvV+Mknn/R6eDHHFoPp0srfV4opfAAAxEBPKTt5+vbbb90UvpEjR+rOO+9UamqqKzvv3bt384wSNRRsLVdBcbnbz23jP9ECAACRr7y8XGlpaW7/gw8+qF4gZsCAAVq5cqXHo4tNdq5kbQ/yNxZrpNeDAQAAP69S6oYbblBVVZXbtzLzxYsX65e//KXeeust3XfffY19OvyMflLts9OUmbrLCygCAIAwGzx4sB555BF98sknev/993X44Ye741Z53rZtW6+HF5NyW9PsHACAmAmlxowZo+OPP97t9+3bV3PnztW6detc4/Nf/epXuzSIBx98UD179lR6erqrvrLeCg056KCD3Ep/tbexY8cqXtDkHACA6PSXv/xFjz76qDufOfXUUzV06FB3/LXXXque1odmWoFvI6EUAACRJrmxJecZGRmaNWuWm8YX1KZNm10ewKRJkzRhwgT3qaEFUvfee68Lvqw/VYcOHerc/6WXXlJZWVn19fXr17sTupNOOknxglAKAIDoZGGUfZhXWFio1q1bVx8/77zz3KrGaHrdWvtbHSzbUOz1UAAAwM+plEpJSVH37t1ds/Omcvfdd+vcc8/VWWedpUGDBrlwyk7KnnjiiXrvbwFYp06dqjcrfbf7x1coVeQuCaUAAIguxcXFKi0trQ6k8vLy3AdyDX0Yh5+PSikAAGJo+p4tWXzddddpw4YNP/vFreJpxowZOuSQQ7YNKDHRXZ82bdpOPcc///lPnXLKKcrKip9V6KiUAgAgOh1zzDF6+umn3f6mTZtclfhdd92lY489Vg8//LDXw4vpnlKrCktUWtF0H6wCAAAPQqkHHnhAU6dOVZcuXdS/f3/tueeeNbbGsPJ1q7rq2LFjjeN2fdWqVTt8vPWesqWVzznnnAbvY59GWol86Bbt8tb7Q6kebQmlAACIJjNnznQLxJgXXnjBnfNYtZQFVSwY0zzatUhVRkqSfD5pxaYSr4cDAABCNHrpNvskL1JYldSQIUO22xh04sSJuvXWWxUryiurtGKTvycClVIAAESXrVu3Kjs72+2/9957bvEYqxL/xS9+4cIpND1bEMf6Ss1fs8WtwNerXfxU1wMAEHOh1M0339xkL96uXTslJSVp9erVNY7bdesXtT1FRUV6/vnnddttt233ftdee61rpB5klVK5ubmKVss3FqvKJ6WnJKp9dprXwwEAAI1gKxe/8sorOu644/Tuu+/q8ssvd8dtFeOWLVt6PbyY7ivlQin6SgEAEN3T95pSamqqRowYocmTJ1cfq6qqctdHjRq13cf+73//c1PzTj/99O3eLy0tzZ3khW6x0k/KPvkDAADR46abbtIf/vAH9ezZ01V6B893rGpq+PDhXg8vZuUGVuDLZwU+AACiu1LKSsy3F4Y0dmU+q2I688wztddee7mTM1uBxqqgbDU+M378eHXt2tVNw6s9dc+mErZt21bxhCbnAABErxNPPFH777+/Vq5cqaFDh1YfP/jgg131FJp3Bb5lVEoBABDdodTLL79c43p5ebm++eYbPfXUU7vUu+nkk0/W2rVr3SeH1tx82LBheuedd6qbny9dutQFYaFs2eRPP/3UfaoYb7aFUvRDAAAgGlmLAtuWLVvmrnfr1m27/THx83ULrMCXv5FKKQAAojqUsqWM6/vUb/DgwZo0aZJ+97vfNXoQF198sdvqM2XKlDrHbNU/ny2hEoeWBlbe697GX4YOAACih7Up+OMf/6i77rpLW7Zscces8fkVV1yh66+/vs4HcWgauYHzpmWBD/cAAECUhlINsVVjzjvvvKZ6OjQgL3Ay1aMtlVIAAEQbC56sBcGf//xn7bfffu6YVX/fcsstKikp0Z/+9CevhxjT0/fWF5WpqLRCWWlNdgoMAAB+hib5jVxcXKz77rvP9X5C87HqMFvKOPTkCgAARA9rd/CPf/xDRx99dPWxPfbYw51DXXjhhYRSzaRleopyMlJUUFyuZRuL1b9TttdDAgAAuxJKtW7dukajcwtKNm/erMzMTP373/9u6vEhxMat5dpSWiF7+7sFVpEBAADRY8OGDRowYECd43bMbkPzTuErWF7uPuAjlAIAIEpDqXvuuadGKGW9D9q3b6+RI0e6wArNJ299kbvs1DJd6SlJXg8HAAA0kq2498ADD7gK81B2zCqm0HxyW2fqh+WFymcFPgAAojeU+u1vf9s8I8FOr7zH1D0AAKLTnXfeqbFjx+qDDz7QqFGj3LFp06YpPz9fb731ltfDi2nBKvP8DazABwBApGj0Ei//+te/9L///a/OcTtmfRLQ/Cvv9SCUAgAgKh144IH66aefdNxxx2nTpk1uO/744/Xjjz/qmWee8Xp4MS34oR6VUgAARHEoNXHiRLVr167O8Q4dOuiOO+5oqnFhO5VS3QmlAACIWl26dHENzV988UW3/fGPf9TGjRvdqnw7a+rUqRo3bpx7Lmur8Morr+zwMVOmTNGee+6ptLQ09e3bV08++aTibfqeCS4aAwAAojCUWrp0qXr16lXneI8ePdxtaD55wVCqLaEUAADxrKioyPWnevDBB3fq/osXL3bTBkePHq1Zs2bpsssu0znnnKN3331X8dTo3Njqe7ZQDwAAiMKeUlYR9d1336lnz541jn/77bdq27ZtU44NtQQ/2aNSCgCA+HbEEUe4bWc98sgj7kPFu+66y10fOHCgPv30U7eAzZgxYxQPugUqpWwl401by9U6K9XrIQEAEPcaXSl16qmn6pJLLtFHH32kyspKt3344Ye69NJLdcoppzTPKKGS8kqtKixx+4RSAACgMayZ+iGHHFLjmIVRdrwhpaWlKiwsrLFFM1u5uH12mtunrxQAAFFaKXX77bdryZIlOvjgg5Wc7H94VVWVxo8fT0+pZuQvNZdapCWrDZ/sAQAQVayZ+fZYw/PmtGrVKnXs2LHGMbtuQVNxcbEyMvxT22r3Eb311lsVS3JbZ2jt5lK3At8e3Vp5PRwAAOJeo0Op1NRUTZo0yTXltJ4EdhIzZMgQ11MKzT91z1aOsYamAAAgeuTk5OzwdvuAL5Jce+21mjBhQvV1C7Byc3MVzew8aubSTVRKAQAQraFUUL9+/dyG8MhbX+QuezB1DwCAqPOvf/3L09fv1KmTVq9eXeOYXW/ZsmW9VVLGVumzLZawAh8AAFHeU+qEE07QX/7ylzrH77zzTp100klNNS7UsnRDsbtk5T0AANBYo0aN0uTJk2sce//9993xeBJcgS9/o/+8CgAARFkoNXXqVB155JF1jtsKMHYbmsfSkOl7AAAgvm3ZssW1UbDNLF682O0vXbq0eupd6HTA888/X4sWLdJVV12luXPn6qGHHtJ///tfXX755YonwUqpZVRKAQAQnaGUnQRZX6naUlJSon5Vlki2dAPT9wAAgN/XX3+t4cOHu81Y7yfbv+mmm9z1lStXVgdUplevXnrzzTddddTQoUN111136R//+IdbgS+eBD/cswVkqqp8Xg8HAIC41+ieUtbU3BqdB096gp5//nkNGjSoKceGAJ/PV10p1Z1QCgCAuHfQQQe584OGPPnkk/U+5ptvvlE865yTrqTEBJVVVmntllJ1bJnu9ZAAAIhrjQ6lbrzxRres8cKFC/WrX/3KHbMeBc8++6xeeOGF5hhj3LOli0vKq5SYIHVtXX8zUgAAAGxfclKiC6asUsqanRNKAQAQZdP3xo0bp1deeUULFizQhRdeqCuuuELLly/Xhx9+qL59+zbPKONcsEqqS6sMpSQ1+lsGAACA2ivwbaSvFAAAXtulhGPs2LH67LPPVFRU5Jpm/vrXv9Yf/vAH16MATS9vvf+kqQcr7wEAADTNCnyBlY0BAIB3drnsxlbaO/PMM9WlSxfXLNOm8n3xxRdNOzo49JMCAABo4kopVuADACC6ekqtWrXKNc785z//6Vbaswqp0tJSN52PJufNJ3jSFFwxBgAAALsmeD7F9D0AAKKoUsp6SfXv31/fffed7r33Xq1YsUL3339/844OTl4glOrRJsvroQAAAEQ1pu8BABCFlVJvv/22LrnkEl1wwQXq169f844KNTB9DwAAoGl0C0zfW1lQrPLKKhaRAQDAQzv9W/jTTz/V5s2bNWLECI0cOVIPPPCA1q1b17yjg7aWVWjt5lK3351G5wAAAD9L+xZpSk1OVJVPWrmpxOvhAAAQ13Y6lPrFL36hxx9/XCtXrtT//d//6fnnn3dNzquqqvT++++7wApNL1hanpOR4jYAAADsusTEBHVrHZjCR18pAAA81eh65aysLJ199tmucur777/XFVdcoT//+c/q0KGDjj766OYZZRzLW1/kLpm6BwAA0DRYgQ8AgMjwsybRW+PzO++8U8uWLdNzzz3XdKNC3X5STN0DAABo2mbnVEoBAOCpJunsmJSUpGOPPVavvfZaUzwdQgQ/waNSCgAAoKkrpViBDwAAL7HcSITLC4RSPQilAAAAmkRu4LyKSikAALxFKBUt0/cIpQAAAJoElVIAAEQGQqkIVlnl07LAyRI9pQAAAJq2p9S6LaUqLqv0ejgAAMQtQqkItrqwRGWVVUpOTFDnHP/JEwAAAH6enIwUZaclu/1lTOEDAMAzhFJRMHWvW+sMJSUmeD0cAACAmJCQkKBu9JUCAMBzhFIRbOn6QD+ptlleDwUAACCm5Lb2V6Ev20hfKQAAvEIoFRVNzpm6BwAA0Cwr8AXOtwAAQPgRSkWwvMBJUo82VEoBAAA0R6UUK/ABAOAdQqkoqJQKfpIHAACAJq6UoqcUAACeIZSKYEvXF7nL7oRSAAAATYrpewAAeI9QKkIVlpRr49Zyt9+9LaEUAABAU7LVjU1hSYUKiv3nXAAAILwIpSJU8FO7tlmpapGW7PVwAAAAYkpmarLatUh1+1RLAQDgDUKpCLV0fWDlPaqkAAAAmkW31v7zrGX0lQIAwBOEUhHe5Jx+UgAAAM07hY8V+AAA8AahVITKC4RSPQilAAAAmgUr8AEA4C1CqQgV7G0QPFkCAABA08oNTN+jpxQAAN4glIpQTN8DAABoXrltAtP3NjJ9DwAALxBKRaCKyiotD5wc9Wib5fVwAAAAYrpSyhqd+3w+r4cDAEDcIZSKQCsLSlRR5VNqcqI6ZKd5PRwAAICY1KVVhhISpJLyKq3dUur1cAAAiDuEUhEob/22qXuJiQleDwcAACAm2QeAnVumu31W4AMAIPwIpSIQ/aQAAADCo1ubbVP4AABAeBFKRaC8DUXuklAKAACgebECHwAAcRxKPfjgg+rZs6fS09M1cuRITZ8+fbv337Rpky666CJ17txZaWlp2m233fTWW28plgRPigilAAAAwrQCH9P3AAAIu2R5aNKkSZowYYIeeeQRF0jde++9GjNmjObNm6cOHTrUuX9ZWZkOPfRQd9sLL7ygrl27Ki8vT61atVIsYfoeAABAmCulmL4HAEB8hVJ33323zj33XJ111lnuuoVTb775pp544gldc801de5vxzds2KDPP/9cKSkp7phVWcUSW4442Oi8R1tCKQAAgOaUW91TikopAADiZvqeVT3NmDFDhxxyyLbBJCa669OmTav3Ma+99ppGjRrlpu917NhRu+++u+644w5VVlY2+DqlpaUqLCyssUWyguJybS6pqHGSBAAAgOadvrdiU7Eqq3xeDwcAgLjiWSi1bt06FyZZuBTKrq9atarexyxatMhN27PHWR+pG2+8UXfddZf++Mc/Nvg6EydOVE5OTvWWm5urSBaskurYMk3pKUleDwcAACCmdcxOV2pSoiqqfFpZQLUUAABx1ei8Maqqqlw/qccee0wjRozQySefrOuvv95N+2vItddeq4KCguotPz9fkYx+UgAAIO7kT5cmnS599vewv3RiYoK6tqbZOQAAcdVTql27dkpKStLq1atrHLfrnTp1qvcxtuKe9ZKyxwUNHDjQVVbZdMDU1NQ6j7EV+myLFsFQiql7AAAgbqxfIM15XVr1gzTq95YUhfXlu7XO0OJ1Ra7Z+Si1DetrAwAQzzyrlLIAyaqdJk+eXKMSyq5b36j67LffflqwYIG7X9BPP/3kwqr6AqlotDTY5LxNltdDAQAACI9Bx0ip2dLGxVLeZ941Ow98OAgAAOJg+t6ECRP0+OOP66mnntKcOXN0wQUXqKioqHo1vvHjx7vpd0F2u62+d+mll7owylbqs0bn1vg8VlRP32vrLyMHAACIealZ0pAT/PvfPBP2l89t7Q+l8lmBDwCA+Ji+Z6wn1Nq1a3XTTTe5KXjDhg3TO++8U938fOnSpW5FviBrUv7uu+/q8ssv1x577KGuXbu6gOrqq69WrNjWU4pKKQAAEEeGj5dmPCnNflU64k4po1XYV+DLp1IKAID4CaXMxRdf7Lb6TJkypc4xm9r3xRdfKBaVVVRpRWDVFxqdAwCAuNJ1T6nDIGnNbOmHF6S9zwnbS3errpQilAIAIJyiavW9WLds41b5fFJmapLatYiNHlkAAAA7JSFBGn6Gf39meKfw5QZW31tdWKqS8sqwvjYAAPGMUCoip+5lKsFOzAAAAOLJHidLiSnSylnSqu/D9rJtslLdh4Jm+Sb6SgEAEC6EUhEk2McguAIMAABAXMlqKw0YG/ZqKfswsLrZOX2lAAAIG0KpCJK33n8S1INQCgAAxKs9A1P4vpsklZeEv9k5K/ABABA2hFKROH2vLaEUAACIU71HSy27SSWbpLlvhL3Z+TIqpQAACBtCqQjtKQUAABCXEpOk4b/x738Tvil8wfYJrMAHAED4EEpFCJ/PRygFAABghlkolSAtmiJtzAvrCnz5G5i+BwBAuBBKRYj1RWXaWlbpVkPuGjgpAgAAiEute0i9D/Tvz/pPWF6SSikAAMKPUCrCmpx3yclQWrJ/SWIAAIC4NTzQ8Pyb/0hVlWELpTZtLdfmkvJmfz0AAEAoFTGCyw8HV34BAACIawOOktJbSYXLpEUfNfvLtUhLVuvMFLfPFD4AAMKDUCrCKqV6tMnyeigAAADeS0mX9jjZvz8zPA3Pg9VSy5jCBwBAWBBKRYjqJudtaXIOAADg7BmYwjf3TalofbO/XG7rYF8pKqUAAAgHQqkIsXRDkbtk5T0AAICATkOkzsOkqnLpu0nN/nLdAm0Ugm0VAABA8yKUirRKKUIpAACAutVS3zwj+XxhqZRi+h4AAOFBKBUBSsortbqw1O0TSgEAAITY/UQpOV1aM1taPjMsPaWCvT4BAEDzIpSKAMES8ez0ZLUKrPoCAAAASRmtpEHH+Pe/ebpZX6p/x2wlJkjz12zRh3NXN+trAQAAQqmIm7qXkJDg9XAAAAAiy/DAFL7vX5TK/H04m0OnnHSdvV8vt3/dSz+osKS82V4LAAAQSkWEYIl4D1beAwAAqKvn/lLrXlLZZmn2q836Ulcc1t+dk60qLNHEt+Y262sBABDvCKUiqFIq2McAAAAAIaySfPjp/v2ZzzTrS2WkJunPx+/h9p+bvlSfL1zXrK8HAEA8I5SKoJ5SNDkHAABowLDTpIREaenn0roFzfpSo/q01Wkju7v9a178XlvLKpr19QAAiFeEUhEgLxBK9WiT5fVQAAAAIlPLLlLfQ/373zRvtZS59ogB6pyT7ira73rvp2Z/PQAA4hGhlMeqqnxUSgEAAOyMPQMNz799Tqps3uql7PQU3XHcELf/xGeLNXPpxmZ9PQAA4hGhlMfWbC5VaUWVkhIT1KVVutfDAQAAiFy7HS5ltZe2rJbmv9fsLzd6QAcdN7yrfD7pqhe+U2lFZbO/JgAA8YRQKkKanHdtlaHkJL4dAAAADUpKkYaeErYpfOamowapXYtULVizRQ982Ly9rAAAiDekIB7LW1/kLm3pYQAAAOzA8PH+y5/elTavavaXa52VqluP3t3tPzxloWavKGz21wQAIF4QSnks2E8ql35SAAAAO9Z+Nyl3pOSr9PeWCoMjh3TSmMEdVVHl01UvfquKyqqwvC4AALGOUCpCpu/R5BwAAGAnDQ80PP/m33INn5pZQkKCbj9md7VMT9YPywv12CeLmv01AQCIB4RSHssLhFI9CKUAAAB2zuDjpNQW0voF0tJpYXnJDi3TdeNRg9z+vR/M18K1W8LyugAAxDJCKY8xfQ8AAKCR0lr4gykzMzwNz82JI7rpgN3aq6yiSle/8J2qqpq/SgsAgFhGKOWhLaUVWrelzO13p9E5AADAztsz0PB89itSSXiaj9s0vjuO211ZqUn6Om+jnp62JCyvCwBArCKUioAqqdaZKWqZnuL1cAAAQBR58MEH1bNnT6Wnp2vkyJGaPn16g/d98sknXaASutnjolq3vaV2/aXyrdIPL4bvZVtn6uojBrj9O9+dV30+BwAAGo9QykM0OQcAALti0qRJmjBhgm6++WbNnDlTQ4cO1ZgxY7RmzZoGH9OyZUutXLmyesvLy1NUS0iQ9gw2PA/fFD5z+sge2qdnG20tq9S1L30vXxiarQMAEIsIpTy0dH0glGqb5fVQAABAFLn77rt17rnn6qyzztKgQYP0yCOPKDMzU0888USDj7HqqE6dOlVvHTt2VNTb4xQpMVlaPkNaPTtsL5uYmKA/nzBEacmJ+nTBOv3v62Vhe20AAGIJoVREVEpleD0UAAAQJcrKyjRjxgwdcsgh1ccSExPd9WnTGl6JbsuWLerRo4dyc3N1zDHH6Mcff9zu65SWlqqwsLDGFnFatJf6H+FJtVTv9i10+aG7uf3b35yt1YUlYX19AABiAaGUh/ICoVSPNlRKAQCAnbNu3TpVVlbWqXSy66tWrar3Mf3793dVVK+++qr+/e9/q6qqSvvuu6+WLWu4wmfixInKycmp3izMikjDAw3Pv31eqigN60ufs38vDemao80lFbrhlR+YxgcAQCMRSnko2Bgzl55SAACgGY0aNUrjx4/XsGHDdOCBB+qll15S+/bt9eijjzb4mGuvvVYFBQXVW35+viJS34Ol7C5S8QZp3lthfenkpETdeeIeSk5M0PuzV+uN71aG9fUBAIh2hFIeqazyadnGQKVUW0IpAACwc9q1a6ekpCStXr26xnG7br2idkZKSoqGDx+uBQsWNHiftLQ01xw9dItIiUnSsNP8+zPDO4XPDOzcUheO7uv2b3ntR20oKgv7GAAAiFaEUh5ZWVCs8kqfUpMS1bFllC/JDAAAwiY1NVUjRozQ5MmTq4/ZdDy7bhVRO8Om/33//ffq3LmzYsLw0/2XCz+UNoW/ouvi0X21W8cWWl9Upltf336vLgAAsA2hlMdNzru1zlBSYoLXwwEAAFFkwoQJevzxx/XUU09pzpw5uuCCC1RUVORW4zM2Vc+m3wXddttteu+997Ro0SLNnDlTp59+uvLy8nTOOecoJrTpJfX8pSSfNOvZsL98arJN4xsqO6V7ddYKTZ5Ts4oNAADUj1DKI0vXB1beY+oeAABopJNPPll/+9vfdNNNN7k+UbNmzdI777xT3fx86dKlWrlyW3+jjRs36txzz9XAgQN15JFHupX0Pv/8cw0aNEgxY/gZ/stZ/7bSsbC//LDcVvrd/r3c/vUv/6DCkvKwjwEAgGiT4IuzZULsJMxWkLGGnV72Rrjznbl6aMpCjR/VQ7cds7tn4wAAANFx7uC1iH8fyoulv/WXSgukM16R+owO+xCKyyp1xN+nasn6rTp1n1xNPH6PsI8BAIBoOm+gUsojeYHpe91ZeQ8AAODnS8mQhpzo3/8m/A3PTUZqkv58gj+Iem56vj5fsM6TcQAAEC0IpTySTygFAADQtPYMTOGb84a0dYMnQ/hF77b6zcjubv/ql77T1rIKT8YBAEA0IJTySF6gp1SPtlleDwUAACA2dB4mdRwiVZZK3//Ps2Fcc8QAdclJV/6GYv3t3Z88GwcAAJGOUMoDBVvLVVDsb36Z2ybD6+EAAADEhoSEbdVSM5+RPGqdmp2eoj8dP8Tt/+vzxZqRt9GTcQAAEOkIpTyQv9FfJdWuRZoyU5O9Hg4AAEDsGHKSlJQmrf5eWjnLs2GM7t9Bxw/v6nKxq1/8TqUVlZ6NBQCASEUo5enUPfpJAQAANKnMNtLAo7ZVS3noxqMGqV2LVC1Ys0X3T17g6VgAAIhEhFIeWEqTcwAAgOYzPDCF7/sXpPJiz4bROitVtx2zu9t/5OOF+nFFgWdjAQAgEhFKeWDphiJ3SSgFAADQDHodKLXqLpUWSLNf83QoRw7prMMHd1JFlc9N46uorPJ0PAAARBJCKQ9QKQUAANCMEhOlYaf797/xdgqfue3YwcrJSNEPywv12CeLvB4OAAARg1DKy1CKnlIAAADNY9hpthyftOQTaYO3QVCH7HTXX8rc+8F8LVy7xdPxAAAQKSIilHrwwQfVs2dPpaena+TIkZo+fXqD933yySeVkJBQY7PHRYvyyiqt2FTi9ntQKQUAANA8WuVKfX7l3//m316PRifs2VUH7tZeZRVVuvqF71RV5fN6SAAAeM7zUGrSpEmaMGGCbr75Zs2cOVNDhw7VmDFjtGbNmgYf07JlS61cubJ6y8vLU7RYsalYlVU+packqn12mtfDAQAAiF17Bhqez3pWqqzwdCj2Qeodxw9RVmqSvs7bqKenLfF0PAAARALPQ6m7775b5557rs466ywNGjRIjzzyiDIzM/XEE09s95d6p06dqreOHTsqWuSt39ZPyr4OAAAANJP+R0oZbaTNK6WFk70ejbq2ytA1Rwxw+3e+O0/5gZYOAADEK09DqbKyMs2YMUOHHHLItgElJrrr06ZNa/BxW7ZsUY8ePZSbm6tjjjlGP/74Y4P3LS0tVWFhYY3NSzQ5BwAACJPkNGnoKf79mU8rEvxmZA/t06uNtpZV6tqXvpfPxzQ+AED88jSUWrdunSorK+tUOtn1VatW1fuY/v37uyqqV199Vf/+979VVVWlfffdV8uWLav3/hMnTlROTk71ZkFWZIRSWZ6OAwAAIC4MD0zh++kdaUvD7SHCJTExQX85YQ+lJSfq0wXr9L+v6z+HBQAgHng+fa+xRo0apfHjx2vYsGE68MAD9dJLL6l9+/Z69NFH673/tddeq4KCguotPz9fXlpaPX0vw9NxAAAAxIWOg6SuI6SqCunb5xQJerXL0oRDd3P7t785W6sL/YvgAAAQbzwNpdq1a6ekpCStXr26xnG7br2idkZKSoqGDx+uBQsW1Ht7Wlqaa4weukVEpVRbpu8BAACEtVpq5jNShEyX+93+vbRHtxxtLqnQDa/8wDQ+AEBc8jSUSk1N1YgRIzR58rbGkzYdz65bRdTOsOl/33//vTp37qxIZycbTN8DAAAIs91PkFIypfXzpfwvFQmSkxJ154l7KCUpQe/PXq03vlvp9ZAAAIi/6XsTJkzQ448/rqeeekpz5szRBRdcoKKiIrcan7GpejYFL+i2227Te++9p0WLFmnmzJk6/fTTlZeXp3POOUeRbuPWcm0prZAtutetNdP3AAAAwiK9pTTo2G3VUhFiQKeWuvCgvm7/ltd+1IaiMq+HBABAfIVSJ598sv72t7/ppptucn2iZs2apXfeeae6+fnSpUu1cuW2T442btyoc889VwMHDtSRRx7pVtP7/PPPNWjQIEW6vPVF7rJTy3SlpyR5PRwAAID4sWdgCt+PL0ulmxUpLhrdV/07Zmt9UZlufb3hFaUBAIhFCb44m8BuIZatwmdNz8PdX+rVWct16fOz3DLA//2/nZueCAAA4vfcIZJE/ftgp7wP7CWtXyCNu08acaYixbf5m3TcQ5+pyif988y9dPDAmitTAwAQq+cNnldKxZP86n5SNDkHAAAIK+ufMPx0//43kTOFzwzNbaVzftnb7V//8g8qLCn3ekgAAIQFoVQY5a33h1I9CKUAAADCb+hpUkKStOwrac1cRZLLD9lNPdtmalVhiSa+Ncfr4QAAEBaEUmFUvfJeW0IpAACAsMvuKO02JiKrpTJSk/SXE/Zw+89Nz9fnC9Z5PSQAAJodoZQXoRSVUgAAAN4YHmh4/u1zUkVkrXY3sndbnf6L7m7/6pe+09ayCq+HBABAsyKUCpOS8kpXjm0IpQAAADzS7zCpRUdp63rpp7cVaa4+fIC65KQrf0OxJr41V1XW/RwAgBhFKBUmyzYWu0VfWqQlq01WqtfDAQAAiE9JydLQU/37MyNrCp/JTk/RHccPcfvPfJGnw+6dqle+Wa6KyiqvhwYAQJMjlArzynu5bTKVYKu/AAAAwNspfAsnSwXLFWkO6t9BNx01SNnpyVqwZosumzRLh9z9sf77Vb7KKginAACxg1Aq7P2kMrweCgAAQHxr11fqvq/kq5JmPatIdPb+vfTZNb/SlWP6q3Vmipas36qrXvxOo/82Rc9MW+JaQwAAEO0IpcIkb70/lOrRNsvroQAAAGDPM7atwlcVmdVHLdNTdNHovi6cumHsQLXPTtPyTcW68dUfdcCdH+kfnyxScRnhFAAgehFKhblSyqbvAQAAwGODjpFSs6VNedKSTxTJMlOTdc4ve+uTq0brtmMGu0boazaX6o9vztH+f/lQD01ZoM0l5V4PEwCARiOUCpOlG4rcZQ9CKQAAAO+lZklDTthWLRUF0lOSNH5UT025crT+fPwQt6Lz+qIy3fnOPO3/l4907wc/qWAr4RQAIHoQSoWBz+cL6SlFKAUAABARho/3X85+TSreqGiRmpyoU/bprg+vOFB3/3qoerfPUkFxue79YL72+8uHuvOduVq/pdTrYQIAsEOEUmGwdkupSsqrlJggdWlFo3MAAICI0HVPqcMgqbJU+v4FRZvkpEQdv2c3vX/5gXrgtOEa0ClbW0or9NCUha5y6o9vzNaawhKvhwkAQIMIpcJgaaDJuQVS9skWAAAAIkBCgjQ80PB85tOKVkmJCTpqjy5665Jf6rEzRmiPbjkqLq/UPz5drP3v/Eg3vfqDa5AOAECkISEJA6buAQAARKg9TpYSU6RV30krv1U0S0xM0GGDO+nVi/bTk2ftrRE9WqusokpPT8vTgXd+pKtf+E556/19TgEAiASEUmGQF6iU6tGWUAoAACCiZLWVBoz178+MjobnO5KQkKCD+nfQC+eP0rPnjtS+fdqqosqnSV/na/TfpujySbO0YM1mr4cJAAChVDjkByqlcqmUAgAAiDx7Bqbwff9fqTx2prlZOLVvn3Z69txf6MULRumg/u1V5ZNe/ma5Dr1nqi76z0zNWVno9TABAHGMUCoM8gKhVI82WV4PBQAAALX1Hi217CaVFEhz3lAsGtGjjZ48ax+9fvH+OmxQR/l80pvfr9QRf/9E5zz1tb7N3+T1EAEAcYhQKgzoKQUAABDBEpOk4b/x738TvQ3Pd8aQbjl6bPxeeueyX2rc0C6u1/sHc1brmAc/0/gnpuurJRu8HiIAII4QSjWz4rJKrd1c6vYJpQAAACLUMAulEqTFU6UNixXrBnRqqftPHa4PJhyoE/bs5lbwm/rTWp30yDSd/Og0fbZgnXxWTgUAQDNKbs4nx7YqqZyMFOVkpng9HADYZZWVlSovL/d6GECTS0lJUVJSktfDgNda95B6HygtmiLN+o/0qxsUD/q0b6G7fj1Ulx7cTw9/vFAvzMjXl4s36Df/+FJ7dm+l3/+qn+tFZf2pAABoaoRSzYypewCinX1SvmrVKm3aRL8RxK5WrVqpU6dO/OEd74af4Q+lPr1HKlonHXiV1LKL4kH3tpmaePwQ/f5XffXY1EV6bvpSzVy6SWc9+ZUGdMrWrwZ00P5922nPHq2VnkKICwBoGoRSzSxvfVH1L3oAiEbBQKpDhw7KzMzkj3bEXOi6detWrVmzxl3v3Lmz10OClwYeLQ0cJ815XZrxL2nWs9I+50r7T5Cy2ioedGmVoVuOHqwLR/fRPz5ZrH9/kae5qza77aEpC5WWnKh9erXRfn3buZBqUOeWSkzk9wIAYNcQSjWzfCqlAET5lL1gINW2bXz8QYb4k5GR4S4tmLKfdabyxbHkVOnkf0tLPpMm3yblfyFNe0Ca8aQ06iL/lp6jeNAhO13XHTlQFxzYR5PnrnE9pj5dsM71Sv1k/jq3mdaZKdq3T7vqkIoPYgEAjUEoFabpez0IpQBEoWAPKauQAmJZ8GfcfuYJpaCe+0lnvyMt+MAfTq36Tvr4L9L0x6T9L5f2PldKjY9/F1tnperEEd3cZpWF89ds0afz1+nzhes0beF6bdxarje/X+k2k9smw4VTFlJZWNUmK9XrLwEAEMEIpZpZHpVSAGIAU/YQ6/gZRx32M9HvUKnPwdKcV6UP/yStny+9f5M07SHpwCul4eP91VVx9P/Jbh2z3Xb2/r1UXlml75Zt0qfz17tKqplLNyp/Q7Gem57vNjO4S8vqkGrvnm2UkUroCwDYhlCqGVVV+bRsQ7HbzyWUAoCo1rNnT1122WVuAxBHEhOlwcdJA8ZJ302SpkyUCvKlN6+QPrtPGn2dNOQkKTH+wpaUpESN6NHGbZce0k9FpRWavniDm+ZnIZX1ofpxRaHbHp26SKnu/q21fz9/SDWka46S6EcFAHGNUKoZrSosUVlllZITE1zTSACA9xUvN998s2655ZZGP+9XX32lrKwsNYXnnntOp59+us4//3w9+OCDTfKcAJpZUrI0/DfSkBOlGU9JU/8qbcqTXv4//2p9v7pBGnCUv8IqTmWlJWv0gA5uM2s2l7gpfjbdz0KqFQUlmrZovdv++u48tUxP1qg+basrqXq1y6JqEQDiDKFUGPpJdWudwadAABAmK1f6+5qYSZMm6aabbtK8efOqj7Vo0aJ63/qjWDP35OQd/zps3759k43xn//8p6666io9+uijuuuuu5Seni6vlJWVKTU1fqYfAT9bcpo08jx/QPXlo9Jn90pr50qTTpe6DJd+daPU51dxHU6FNks/ZlhXt9m/t4vXFVU3TP984XoVllTo3R9Xu810yUnXvoGG6fv2beseDwCIbYleDyCWLV0f6CfVtmk+WQcA7FinTp2qt5ycHPepe/D63LlzlZ2drbffflsjRoxQWlqaPv30Uy1cuFDHHHOMOnbs6EKrvffeWx988EGd6Xv33ntv9XV73n/84x867rjjXJPsfv366bXXXtvh+BYvXqzPP/9c11xzjXbbbTe99NJLde7zxBNPaPDgwW58nTt31sUXX1x9m62G+H//939urBZm7b777nrjjTfcbVYBNmzYsBrPZWO2sQf99re/1bHHHqs//elP6tKli/r37++OP/PMM9prr73c+2Pv1WmnneZWowv1448/6qijjlLLli3d/X75y1+6927q1KlKSUnRqlWratzfpjrafYCYlJol/XKCdOl30i//IKVkSSu+kf59vPTkUdLSL70eYUSxfzN7t2+hM0b11KNn7KVZNx2mVy7aT1eO6a9Rvdu6qX1WSfXCjGW6bNIs7fOnyRpzz1Td9vpsfTh3tbaUVnj9JQAAmgGVUmGolOrehql7AGKDfdJdXF7pyWtnpCQ12bQOC4T+9re/qXfv3mrdurXy8/N15JFHuqDGgqCnn35a48aNcxVW3bt3b/B5br31Vt15553661//qvvvv1+/+c1vlJeXpzZt2jT4mH/9618aO3asC8xsCp9VTVkAFPTwww9rwoQJ+vOf/6wjjjhCBQUF+uyzz9xtVVVV7tjmzZv173//W3369NHs2bMbvVrc5MmTXbD0/vvvVx+zVeduv/12F1JZGGVjsADrrbfecrcvX75cBxxwgA466CB9+OGH7vE2roqKCnfc3ksLtq688srq5/vPf/7j3h8gpmW0kg6+URp5vvTp3dJX/5DyPpWeOEzqN8Y/ra/zHl6PMuLYLIJhua3cdtHoviouq9RXSzbos4X+qX7Wh2re6s1ue+Kzxa4dxtDcVurfKVt92rdQn/ZZ6tuhhbrkZCiRGQkAELUIpcISStHkHEBssEBq0E3vevLas28bo8zUpvm1ddttt+nQQw+tvm4h0tChQ6uvWzjz8ssvu8qn0Cql2iy0OfXUU93+HXfcofvuu0/Tp0/X4YcfXu/9LVR68sknXYBlTjnlFF1xxRWueqpXr17u2B//+Ed37NJLL61+nFVuGavesuefM2eOq7IyFgY1lvXGsiqv0Gl7Z599dvW+Pad9Lfa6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ihh//vOflZCQoMsuu0zxbPny5Tr99NPVtm1bZWRkaMiQIfr6668VjyorK3XjjTeqV69e7r3o06ePbr/9dsVT27+pU6dq3Lhx6tKli/v/45VXXqlxu70XN910kzp37uzeo0MOOUTz589XPL4f5eXluvrqq93/M1lZWe4+48eP14oVKxSvPx+hzj//fHefe++9N6xjxK7j/GkbzqG2j3Mozp9qi/dzKM6fauL8KfrOoQilmtCkSZM0YcIE18F+5syZGjp0qMaMGaM1a9Yo3nz88ce66KKL9MUXX+j99993/wAcdthhKioqUrz76quv9Oijj2qPPfZQPNu4caP2228/paSk6O2339bs2bN11113qXXr1opHf/nLX/Twww/rgQce0Jw5c9z1O++8U/fff7/ihf37YP9u2h+n9bH347777tMjjzyiL7/80p1M2L+xJSUlirf3Y+vWre73jJ2E2+VLL73k/mg9+uijFa8/H0Evv/yy+91jJ16IDpw/1cQ5VMM4h+L8qT7xfg7F+VNNnD9F4TmUrb6HprHPPvv4LrroourrlZWVvi5duvgmTpzoi3dr1qyxjyp8H3/8sS+ebd682devXz/f+++/7zvwwAN9l156qS9eXX311b7999/f62FEjLFjx/rOPvvsGseOP/54329+8xtfPLJ/L15++eXq61VVVb5OnTr5/vrXv1Yf27Rpky8tLc333HPP+eLt/ajP9OnT3f3y8vJ88fp+LFu2zNe1a1ffDz/84OvRo4fvnnvu8WR8aBzOn7aPcyg/zqH8OH+qi3OobTh/qonzp+g4h6JSqomUlZVpxowZrhwyKDEx0V2fNm2a4l1BQYG7bNOmjeKZffI5duzYGj8n8eq1117TXnvtpZNOOslNTxg+fLgef/xxxat9991XkydP1k8//eSuf/vtt/r00091xBFHeD20iLB48WKtWrWqxv87OTk5bpoP/8Zu+3fWyq1btWqleFRVVaUzzjhDV155pQYPHuz1cLCTOH/aMc6h/DiH8uP8qS7OoRrG+dOOxfv5UyScQyWH/RVj1Lp169x85o4dO9Y4btfnzp2reGY/5Dbv30qNd9999/9v725CouriOI7/fckyUbAkLcJCEl+Kgl6R2tQseoHASMSQmGoRVpZELSKTCrKlFS2CgXJlSQW9U4LlIgKxRaZBCVFUEPZCC5sgN934H3Hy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",
      "text/plain": [
       "<Figure size 1200x500 with 2 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "# Step 5: Plot Training and Validation Accuracy & Loss\n",
    "import matplotlib.pyplot as plt\n",
    "\n",
    "# Accuracy plot\n",
    "plt.figure(figsize=(12,5))\n",
    "plt.subplot(1,2,1)\n",
    "plt.plot(history.history['accuracy'], label='Train Accuracy')\n",
    "plt.plot(history.history['val_accuracy'], label='Validation Accuracy')\n",
    "plt.title('Model Accuracy')\n",
    "plt.xlabel('Epoch')\n",
    "plt.ylabel('Accuracy')\n",
    "plt.legend(loc='lower right')\n",
    "\n",
    "# Loss plot\n",
    "plt.subplot(1,2,2)\n",
    "plt.plot(history.history['loss'], label='Train Loss')\n",
    "plt.plot(history.history['val_loss'], label='Validation Loss')\n",
    "plt.title('Model Loss')\n",
    "plt.xlabel('Epoch')\n",
    "plt.ylabel('Loss')\n",
    "plt.legend(loc='upper right')\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {
    "id": "hcEo4OzqjcS6"
   },
   "source": [
    "Load Test Data, Predict, and Save Results"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 114,
   "metadata": {
    "executionInfo": {
     "elapsed": 5356,
     "status": "ok",
     "timestamp": 1754308382025,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "o3T-0DX6i1TB"
   },
   "outputs": [],
   "source": [
    "# Step 6: Load Test Data, Predict, and Save Results\n",
    "\n",
    "import zipfile\n",
    "import os\n",
    "from tensorflow.keras.models import load_model\n",
    "import pandas as pd\n",
    "import cv2\n",
    "import numpy as np\n",
    "\n",
    "# Paths\n",
    "test_path = '/content/GTSRB'\n",
    "test_csv = os.path.join(test_path, 'Test.csv')\n",
    "test_images_dir = test_path # Corrected path to the test images directory\n",
    "\n",
    "# Load test data\n",
    "test_df = pd.read_csv(test_csv)\n",
    "X_test = []\n",
    "image_ids = []\n",
    "\n",
    "for idx, row in test_df.iterrows():\n",
    "    img_path = os.path.join(test_images_dir, row['Path'])  # e.g., /content/GTSRB/Test/00001.png\n",
    "    img = cv2.imread(img_path)\n",
    "    if img is not None:\n",
    "        img = cv2.resize(img, (image_size, image_size)) # Resize to the expected input shape of the model\n",
    "        X_test.append(img)\n",
    "        image_ids.append(row['Path'])\n",
    "    else:\n",
    "        print(f\"Warning: Could not read image {img_path}\")\n",
    "\n",
    "X_test = np.array(X_test)\n",
    "X_test = X_test / 255.0\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 115,
   "metadata": {
    "colab": {
     "base_uri": "https://localhost:8080/",
     "height": 497
    },
    "executionInfo": {
     "elapsed": 66,
     "status": "ok",
     "timestamp": 1754308387044,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "K8zJ5TVbkdh3",
    "outputId": "6c77c4f1-4147-4174-a148-54fd3f6ba5b0"
   },
   "outputs": [
    {
     "data": {
      "text/html": [
       "<pre style=\"white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace\"><span style=\"font-weight: bold\">Model: \"functional_4\"</span>\n",
       "</pre>\n"
      ],
      "text/plain": [
       "\u001b[1mModel: \"functional_4\"\u001b[0m\n"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "text/html": [
       "<pre style=\"white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace\">┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┓\n",
       "┃<span style=\"font-weight: bold\"> Layer (type)                         </span>┃<span style=\"font-weight: bold\"> Output Shape                </span>┃<span style=\"font-weight: bold\">         Param # </span>┃\n",
       "┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━┩\n",
       "│ input_layer_5 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">InputLayer</span>)           │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">32</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">32</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">3</span>)           │               <span style=\"color: #00af00; text-decoration-color: #00af00\">0</span> │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ conv2d_12 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">Conv2D</span>)                   │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">30</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">30</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">32</span>)          │             <span style=\"color: #00af00; text-decoration-color: #00af00\">896</span> │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ max_pooling2d_12 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">MaxPooling2D</span>)      │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">15</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">15</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">32</span>)          │               <span style=\"color: #00af00; text-decoration-color: #00af00\">0</span> │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ conv2d_13 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">Conv2D</span>)                   │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">13</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">13</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">64</span>)          │          <span style=\"color: #00af00; text-decoration-color: #00af00\">18,496</span> │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ max_pooling2d_13 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">MaxPooling2D</span>)      │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">6</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">6</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">64</span>)            │               <span style=\"color: #00af00; text-decoration-color: #00af00\">0</span> │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ conv2d_14 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">Conv2D</span>)                   │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">4</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">4</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">128</span>)           │          <span style=\"color: #00af00; text-decoration-color: #00af00\">73,856</span> │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ max_pooling2d_14 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">MaxPooling2D</span>)      │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">2</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">2</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">128</span>)           │               <span style=\"color: #00af00; text-decoration-color: #00af00\">0</span> │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ flatten_4 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">Flatten</span>)                  │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">512</span>)                 │               <span style=\"color: #00af00; text-decoration-color: #00af00\">0</span> │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ dense_8 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">Dense</span>)                      │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">128</span>)                 │          <span style=\"color: #00af00; text-decoration-color: #00af00\">65,664</span> │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ dropout_4 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">Dropout</span>)                  │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">128</span>)                 │               <span style=\"color: #00af00; text-decoration-color: #00af00\">0</span> │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ dense_9 (<span style=\"color: #0087ff; text-decoration-color: #0087ff\">Dense</span>)                      │ (<span style=\"color: #00d7ff; text-decoration-color: #00d7ff\">None</span>, <span style=\"color: #00af00; text-decoration-color: #00af00\">43</span>)                  │           <span style=\"color: #00af00; text-decoration-color: #00af00\">5,547</span> │\n",
       "└──────────────────────────────────────┴─────────────────────────────┴─────────────────┘\n",
       "</pre>\n"
      ],
      "text/plain": [
       "┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┓\n",
       "┃\u001b[1m \u001b[0m\u001b[1mLayer (type)                        \u001b[0m\u001b[1m \u001b[0m┃\u001b[1m \u001b[0m\u001b[1mOutput Shape               \u001b[0m\u001b[1m \u001b[0m┃\u001b[1m \u001b[0m\u001b[1m        Param #\u001b[0m\u001b[1m \u001b[0m┃\n",
       "┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━┩\n",
       "│ input_layer_5 (\u001b[38;5;33mInputLayer\u001b[0m)           │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m32\u001b[0m, \u001b[38;5;34m32\u001b[0m, \u001b[38;5;34m3\u001b[0m)           │               \u001b[38;5;34m0\u001b[0m │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ conv2d_12 (\u001b[38;5;33mConv2D\u001b[0m)                   │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m30\u001b[0m, \u001b[38;5;34m30\u001b[0m, \u001b[38;5;34m32\u001b[0m)          │             \u001b[38;5;34m896\u001b[0m │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ max_pooling2d_12 (\u001b[38;5;33mMaxPooling2D\u001b[0m)      │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m15\u001b[0m, \u001b[38;5;34m15\u001b[0m, \u001b[38;5;34m32\u001b[0m)          │               \u001b[38;5;34m0\u001b[0m │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ conv2d_13 (\u001b[38;5;33mConv2D\u001b[0m)                   │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m13\u001b[0m, \u001b[38;5;34m13\u001b[0m, \u001b[38;5;34m64\u001b[0m)          │          \u001b[38;5;34m18,496\u001b[0m │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ max_pooling2d_13 (\u001b[38;5;33mMaxPooling2D\u001b[0m)      │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m6\u001b[0m, \u001b[38;5;34m6\u001b[0m, \u001b[38;5;34m64\u001b[0m)            │               \u001b[38;5;34m0\u001b[0m │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ conv2d_14 (\u001b[38;5;33mConv2D\u001b[0m)                   │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m4\u001b[0m, \u001b[38;5;34m4\u001b[0m, \u001b[38;5;34m128\u001b[0m)           │          \u001b[38;5;34m73,856\u001b[0m │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ max_pooling2d_14 (\u001b[38;5;33mMaxPooling2D\u001b[0m)      │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m2\u001b[0m, \u001b[38;5;34m2\u001b[0m, \u001b[38;5;34m128\u001b[0m)           │               \u001b[38;5;34m0\u001b[0m │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ flatten_4 (\u001b[38;5;33mFlatten\u001b[0m)                  │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m512\u001b[0m)                 │               \u001b[38;5;34m0\u001b[0m │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ dense_8 (\u001b[38;5;33mDense\u001b[0m)                      │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m128\u001b[0m)                 │          \u001b[38;5;34m65,664\u001b[0m │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ dropout_4 (\u001b[38;5;33mDropout\u001b[0m)                  │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m128\u001b[0m)                 │               \u001b[38;5;34m0\u001b[0m │\n",
       "├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤\n",
       "│ dense_9 (\u001b[38;5;33mDense\u001b[0m)                      │ (\u001b[38;5;45mNone\u001b[0m, \u001b[38;5;34m43\u001b[0m)                  │           \u001b[38;5;34m5,547\u001b[0m │\n",
       "└──────────────────────────────────────┴─────────────────────────────┴─────────────────┘\n"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "text/html": [
       "<pre style=\"white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace\"><span style=\"font-weight: bold\"> Total params: </span><span style=\"color: #00af00; text-decoration-color: #00af00\">493,379</span> (1.88 MB)\n",
       "</pre>\n"
      ],
      "text/plain": [
       "\u001b[1m Total params: \u001b[0m\u001b[38;5;34m493,379\u001b[0m (1.88 MB)\n"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "text/html": [
       "<pre style=\"white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace\"><span style=\"font-weight: bold\"> Trainable params: </span><span style=\"color: #00af00; text-decoration-color: #00af00\">164,459</span> (642.42 KB)\n",
       "</pre>\n"
      ],
      "text/plain": [
       "\u001b[1m Trainable params: \u001b[0m\u001b[38;5;34m164,459\u001b[0m (642.42 KB)\n"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "text/html": [
       "<pre style=\"white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace\"><span style=\"font-weight: bold\"> Non-trainable params: </span><span style=\"color: #00af00; text-decoration-color: #00af00\">0</span> (0.00 B)\n",
       "</pre>\n"
      ],
      "text/plain": [
       "\u001b[1m Non-trainable params: \u001b[0m\u001b[38;5;34m0\u001b[0m (0.00 B)\n"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "text/html": [
       "<pre style=\"white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace\"><span style=\"font-weight: bold\"> Optimizer params: </span><span style=\"color: #00af00; text-decoration-color: #00af00\">328,920</span> (1.25 MB)\n",
       "</pre>\n"
      ],
      "text/plain": [
       "\u001b[1m Optimizer params: \u001b[0m\u001b[38;5;34m328,920\u001b[0m (1.25 MB)\n"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "model.summary()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {
    "id": "O5a4-qEykR2u"
   },
   "source": [
    "Evaluate Model Performance on Validation Data"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 116,
   "metadata": {
    "colab": {
     "base_uri": "https://localhost:8080/"
    },
    "executionInfo": {
     "elapsed": 32,
     "status": "ok",
     "timestamp": 1754308389663,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "NWzDt4aXlkQ6",
    "outputId": "79c9523c-fd92-48bd-bdaa-af90efc70621"
   },
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "(12630, 32, 32, 3)\n",
      "float64\n"
     ]
    }
   ],
   "source": [
    "print(X_test.shape)\n",
    "print(X_test.dtype)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 117,
   "metadata": {
    "executionInfo": {
     "elapsed": 1330,
     "status": "ok",
     "timestamp": 1754308393018,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "uhgPB3LMlsOl"
   },
   "outputs": [],
   "source": [
    "import numpy as np\n",
    "import cv2\n",
    "\n",
    "# Convert to numpy array if it's a list\n",
    "if isinstance(X_test, list):\n",
    "    X_test = np.array(X_test)\n",
    "\n",
    "# Resize if needed\n",
    "if X_test.shape[1:3] != (30, 30):\n",
    "    X_test = np.array([cv2.resize(img, (30, 30)) for img in X_test])\n",
    "\n",
    "# Convert grayscale to RGB\n",
    "if X_test.shape[-1] != 3:\n",
    "    X_test = np.stack([cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) for img in X_test])\n",
    "\n",
    "# Normalize\n",
    "X_test = X_test.astype('float32') / 255.0\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 118,
   "metadata": {
    "colab": {
     "base_uri": "https://localhost:8080/"
    },
    "executionInfo": {
     "elapsed": 11454,
     "status": "ok",
     "timestamp": 1754308736096,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "mABBwKqrmWyz",
    "outputId": "5e0543d7-7bc0-43dd-9439-a5a29c758b1f"
   },
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\u001b[1m395/395\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m1s\u001b[0m 3ms/step\n"
     ]
    }
   ],
   "source": [
    "# Resize and normalize test data correctly\n",
    "X_test = np.stack([cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (32, 32)) for img in X_test])\n",
    "X_test = X_test.astype('float32') / 255.0\n",
    "\n",
    "# Prediction\n",
    "predictions = model.predict(X_test)\n",
    "predicted_classes = np.argmax(predictions, axis=1)\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 120,
   "metadata": {
    "colab": {
     "base_uri": "https://localhost:8080/"
    },
    "executionInfo": {
     "elapsed": 36,
     "status": "ok",
     "timestamp": 1754308745326,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "bmSxnOe07n6y",
    "outputId": "014814ef-1851-44b0-9428-d6ba204ffff4"
   },
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Results saved to submission.csv\n"
     ]
    }
   ],
   "source": [
    "\n",
    "# Save to CSV\n",
    "results = pd.DataFrame({'ImageId': image_ids, 'PredictedClassId': predicted_classes})\n",
    "results.to_csv('submission.csv', index=False)\n",
    "print(\"Results saved to submission.csv\")\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 121,
   "metadata": {
    "colab": {
     "base_uri": "https://localhost:8080/",
     "height": 1000
    },
    "executionInfo": {
     "elapsed": 57630,
     "status": "ok",
     "timestamp": 1754308807434,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "ElT470Y0kSlq",
    "outputId": "99115f53-9602-49b6-9f6b-b462615a1f41"
   },
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Shape of X_val before prediction: (7842, 32, 32, 3)\n",
      "Data type of X_val before prediction: float32\n",
      "\u001b[1m246/246\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m1s\u001b[0m 3ms/step\n",
      "              precision    recall  f1-score   support\n",
      "\n",
      "           0       1.00      1.00      1.00        44\n",
      "           1       1.00      1.00      1.00       474\n",
      "           2       0.99      1.00      0.99       452\n",
      "           3       1.00      0.98      0.99       295\n",
      "           4       1.00      0.99      1.00       420\n",
      "           5       0.95      1.00      0.97       332\n",
      "           6       1.00      1.00      1.00        82\n",
      "           7       1.00      0.97      0.99       276\n",
      "           8       1.00      0.99      0.99       283\n",
      "           9       1.00      0.99      1.00       304\n",
      "          10       0.99      0.99      0.99       349\n",
      "          11       1.00      0.99      0.99       242\n",
      "          12       1.00      1.00      1.00       454\n",
      "          13       1.00      1.00      1.00       441\n",
      "          14       0.99      1.00      1.00       167\n",
      "          15       0.99      1.00      1.00       127\n",
      "          16       1.00      1.00      1.00        65\n",
      "          17       1.00      1.00      1.00       231\n",
      "          18       0.99      1.00      1.00       238\n",
      "          19       1.00      0.98      0.99        49\n",
      "          20       1.00      0.97      0.99        78\n",
      "          21       0.97      1.00      0.98        63\n",
      "          22       1.00      1.00      1.00        86\n",
      "          23       1.00      1.00      1.00       109\n",
      "          24       0.98      1.00      0.99        59\n",
      "          25       1.00      1.00      1.00       298\n",
      "          26       1.00      0.99      1.00       122\n",
      "          27       1.00      0.98      0.99        47\n",
      "          28       1.00      0.98      0.99        99\n",
      "          29       0.98      1.00      0.99        59\n",
      "          30       0.97      1.00      0.98        95\n",
      "          31       1.00      1.00      1.00       160\n",
      "          32       0.98      1.00      0.99        41\n",
      "          33       0.99      1.00      1.00       138\n",
      "          34       0.99      0.98      0.98        88\n",
      "          35       1.00      1.00      1.00       224\n",
      "          36       1.00      1.00      1.00        80\n",
      "          37       1.00      1.00      1.00        47\n",
      "          38       1.00      1.00      1.00       418\n",
      "          39       1.00      1.00      1.00        58\n",
      "          40       0.98      1.00      0.99        60\n",
      "          41       1.00      0.98      0.99        47\n",
      "          42       1.00      1.00      1.00        41\n",
      "\n",
      "    accuracy                           0.99      7842\n",
      "   macro avg       0.99      0.99      0.99      7842\n",
      "weighted avg       0.99      0.99      0.99      7842\n",
      "\n"
     ]
    },
    {
     "data": {
      "image/png": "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",
      "text/plain": [
       "<Figure size 1200x1000 with 2 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "from sklearn.metrics import classification_report, confusion_matrix\n",
    "import seaborn as sns\n",
    "import matplotlib.pyplot as plt\n",
    "import numpy as np\n",
    "\n",
    "# Evaluate on validation data using the already trained 'model' object\n",
    "print(\"Shape of X_val before prediction:\", X_val.shape)\n",
    "print(\"Data type of X_val before prediction:\", X_val.dtype)\n",
    "y_pred_probs = model.predict(X_val)\n",
    "y_pred = np.argmax(y_pred_probs, axis=1)\n",
    "y_true = np.argmax(Y_val, axis=1) # Convert one-hot encoded Y_val back to class IDs\n",
    "\n",
    "print(classification_report(y_true, y_pred))\n",
    "\n",
    "# Confusion Matrix\n",
    "cm = confusion_matrix(y_true, y_pred)\n",
    "plt.figure(figsize=(12, 10))\n",
    "sns.heatmap(cm, annot=True, fmt=\"d\", cmap=\"Blues\")\n",
    "plt.title(\"Confusion Matrix\")\n",
    "plt.xlabel(\"Predicted\")\n",
    "plt.ylabel(\"Actual\")\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 122,
   "metadata": {
    "colab": {
     "base_uri": "https://localhost:8080/"
    },
    "executionInfo": {
     "elapsed": 65,
     "status": "ok",
     "timestamp": 1754309571035,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "tub4CuJalbYK",
    "outputId": "e9cf6b1a-5628-458a-9335-a9fa942f796e"
   },
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Model saved as 'traffic_sign_cnn_model.h5'\n"
     ]
    }
   ],
   "source": [
    "# Step 8: Save the Trained Model for Future Use\n",
    "\n",
    "# Save the model architecture, weights, and optimizer state\n",
    "model.save('traffic_sign_cnn_model.keras')\n",
    "print(\"Model saved as 'traffic_sign_cnn_model.h5'\")\n",
    "\n",
    "# Optional: To load the model later\n",
    "# from tensorflow.keras.models import load_model\n",
    "# model = load_model('traffic_sign_cnn_model.h5')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 142,
   "metadata": {
    "colab": {
     "base_uri": "https://localhost:8080/"
    },
    "executionInfo": {
     "elapsed": 159,
     "status": "ok",
     "timestamp": 1754309604842,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "TPvYRd8SmBdj",
    "outputId": "32484ee6-27e8-4f0f-d6f5-1bd27c22764c",
    "scrolled": true
   },
   "outputs": [],
   "source": [
    "import cv2\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "from tensorflow.keras.models import load_model\n",
    "\n",
    "# Step 1: Load the trained model\n",
    "model = load_model(r\"C:\\Users\\Neel\\OneDrive\\Documents\\Capestone/traffic_sign_cnn_model.keras\")\n",
    "\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 143,
   "metadata": {
    "colab": {
     "base_uri": "https://localhost:8080/"
    },
    "executionInfo": {
     "elapsed": 5552,
     "status": "ok",
     "timestamp": 1754309626920,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "I9Z2rf16cBVB",
    "outputId": "f1cfbec5-3c11-404b-ff72-f406d6fbd959"
   },
   "outputs": [],
   "source": [
    "!pip install gradio --quiet"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 144,
   "metadata": {
    "executionInfo": {
     "elapsed": 155,
     "status": "ok",
     "timestamp": 1754309637425,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "KXwqc0Ka9Z3-"
   },
   "outputs": [],
   "source": [
    "import cv2\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "from tensorflow.keras.models import load_model\n",
    "import gradio as gr\n",
    "\n",
    "\n",
    "# Step 1: Load the trained model\n",
    "model = load_model(r\"C:\\Users\\Neel\\OneDrive\\Documents\\Capestone/traffic_sign_cnn_model.keras\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 145,
   "metadata": {
    "executionInfo": {
     "elapsed": 5,
     "status": "ok",
     "timestamp": 1754309641651,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "zZnMR9WM9gGZ"
   },
   "outputs": [],
   "source": [
    "class_labels = [\n",
    "    \"Speed limit (20km/h)\", \"Speed limit (30km/h)\", \"Speed limit (50km/h)\", \"Speed limit (60km/h)\",\n",
    "    \"Speed limit (70km/h)\", \"Speed limit (80km/h)\", \"End of speed limit (80km/h)\", \"Speed limit (100km/h)\",\n",
    "    \"Speed limit (120km/h)\", \"No passing\", \"No passing for vehicles over 3.5 metric tons\",\n",
    "    \"Right-of-way at the next intersection\", \"Priority road\", \"Yield\", \"Stop\",\n",
    "    \"No vehicles\", \"Vehicles over 3.5 metric tons prohibited\", \"No entry\",\n",
    "    \"General caution\", \"Dangerous curve to the left\", \"Dangerous curve to the right\",\n",
    "    \"Double curve\", \"Bumpy road\", \"Slippery road\", \"Road narrows on the right\",\n",
    "    \"Road work\", \"Traffic signals\", \"Pedestrians\", \"Children crossing\", \"Bicycles crossing\",\n",
    "    \"Beware of ice/snow\", \"Wild animals crossing\", \"End of all speed and passing limits\",\n",
    "    \"Stop Sign\", \"Turn left ahead\", \"Ahead only\", \"Go straight or right\",\n",
    "    \"Go straight or left\", \"Keep right\", \"Keep left\", \"Roundabout mandatory\",\n",
    "    \"End of no passing\", \"End of no passing by vehicles over 3.5 metric tons\"\n",
    "]\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 146,
   "metadata": {
    "executionInfo": {
     "elapsed": 12,
     "status": "ok",
     "timestamp": 1754309644532,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "nKMVDSxi9kpm"
   },
   "outputs": [],
   "source": [
    "def predict_traffic_sign(image):\n",
    "    image = cv2.resize(image, (32, 32))\n",
    "    image = image / 255.0\n",
    "    image = np.expand_dims(image, axis=0)\n",
    "    prediction = model.predict(image)\n",
    "    class_id = np.argmax(prediction)\n",
    "    label = class_labels[class_id]\n",
    "    confidence = prediction[0][class_id] * 100\n",
    "    return f\"Prediction: {label} (Confidence: {confidence:.2f}%)\"\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 150,
   "metadata": {
    "colab": {
     "base_uri": "https://localhost:8080/",
     "height": 646
    },
    "executionInfo": {
     "elapsed": 2765,
     "status": "ok",
     "timestamp": 1754309649645,
     "user": {
      "displayName": "TYDS PROJECT",
      "userId": "07658713292312783944"
     },
     "user_tz": -330
    },
    "id": "Pcwui61i9nQT",
    "outputId": "e1dd9896-0c3e-45b5-b91a-762648ecdd5e"
   },
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "* Running on local URL:  http://127.0.0.1:7870\n",
      "* To create a public link, set `share=True` in `launch()`.\n"
     ]
    },
    {
     "data": {
      "text/html": [
       "<div><iframe src=\"http://127.0.0.1:7870/\" width=\"100%\" height=\"500\" allow=\"autoplay; camera; microphone; clipboard-read; clipboard-write;\" frameborder=\"0\" allowfullscreen></iframe></div>"
      ],
      "text/plain": [
       "<IPython.core.display.HTML object>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "text/plain": []
     },
     "execution_count": 150,
     "metadata": {},
     "output_type": "execute_result"
    },
    {
     "name": "stderr",
     "output_type": "stream",
     "text": [
      "ERROR:    Exception in ASGI application\n",
      "Traceback (most recent call last):\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\uvicorn\\protocols\\http\\httptools_impl.py\", line 409, in run_asgi\n",
      "    result = await app(  # type: ignore[func-returns-value]\n",
      "             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n",
      "        self.scope, self.receive, self.send\n",
      "        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n",
      "    )\n",
      "    ^\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\uvicorn\\middleware\\proxy_headers.py\", line 60, in __call__\n",
      "    return await self.app(scope, receive, send)\n",
      "           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\fastapi\\applications.py\", line 1054, in __call__\n",
      "    await super().__call__(scope, receive, send)\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\starlette\\applications.py\", line 113, in __call__\n",
      "    await self.middleware_stack(scope, receive, send)\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\starlette\\middleware\\errors.py\", line 186, in __call__\n",
      "    raise exc\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\starlette\\middleware\\errors.py\", line 164, in __call__\n",
      "    await self.app(scope, receive, _send)\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\gradio\\brotli_middleware.py\", line 74, in __call__\n",
      "    return await self.app(scope, receive, send)\n",
      "           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\gradio\\route_utils.py\", line 882, in __call__\n",
      "    await self.app(scope, receive, send)\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\starlette\\middleware\\exceptions.py\", line 63, in __call__\n",
      "    await wrap_app_handling_exceptions(self.app, conn)(scope, receive, send)\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\starlette\\_exception_handler.py\", line 53, in wrapped_app\n",
      "    raise exc\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\starlette\\_exception_handler.py\", line 42, in wrapped_app\n",
      "    await app(scope, receive, sender)\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\starlette\\routing.py\", line 716, in __call__\n",
      "    await self.middleware_stack(scope, receive, send)\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\starlette\\routing.py\", line 736, in app\n",
      "    await route.handle(scope, receive, send)\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\starlette\\routing.py\", line 290, in handle\n",
      "    await self.app(scope, receive, send)\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\starlette\\routing.py\", line 78, in app\n",
      "    await wrap_app_handling_exceptions(app, request)(scope, receive, send)\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\starlette\\_exception_handler.py\", line 53, in wrapped_app\n",
      "    raise exc\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\starlette\\_exception_handler.py\", line 42, in wrapped_app\n",
      "    await app(scope, receive, sender)\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\starlette\\routing.py\", line 75, in app\n",
      "    response = await f(request)\n",
      "               ^^^^^^^^^^^^^^^^\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\fastapi\\routing.py\", line 302, in app\n",
      "    raw_response = await run_endpoint_function(\n",
      "                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n",
      "    ...<3 lines>...\n",
      "    )\n",
      "    ^\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\fastapi\\routing.py\", line 213, in run_endpoint_function\n",
      "    return await dependant.call(**values)\n",
      "           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\gradio\\routes.py\", line 1671, in get_upload_progress\n",
      "    await asyncio.wait_for(\n",
      "        file_upload_statuses.is_tracked(upload_id), timeout=3\n",
      "    )\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\asyncio\\tasks.py\", line 507, in wait_for\n",
      "    return await fut\n",
      "           ^^^^^^^^^\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\gradio\\route_utils.py\", line 528, in is_tracked\n",
      "    return await self._signals[upload_id].wait()\n",
      "           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\asyncio\\locks.py\", line 210, in wait\n",
      "    fut = self._get_loop().create_future()\n",
      "          ~~~~~~~~~~~~~~^^\n",
      "  File \"C:\\Users\\Neel\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\asyncio\\mixins.py\", line 20, in _get_loop\n",
      "    raise RuntimeError(f'{self!r} is bound to a different event loop')\n",
      "RuntimeError: <asyncio.locks.Event object at 0x000001356370BB30 [unset]> is bound to a different event loop\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\u001b[1m1/1\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 51ms/step\n"
     ]
    }
   ],
   "source": [
    "import asyncio\n",
    "import sys\n",
    "\n",
    "if sys.platform.startswith(\"win\"):\n",
    "    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())\n",
    "\n",
    "interface = gr.Interface(fn=predict_traffic_sign,\n",
    "                         inputs=gr.Image(type=\"numpy\"),\n",
    "                         outputs=\"text\")\n",
    "interface.launch()\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 129,
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Loaded as API: http://127.0.0.1:7863/ ✔\n",
      "\u001b[1m1/1\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 45ms/step\n",
      "Prediction: Stop Sign (Confidence: 99.97%)\n",
      "\u001b[1m1/1\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 54ms/step\n"
     ]
    }
   ],
   "source": [
    "from gradio_client import Client, handle_file\n",
    "\n",
    "client = Client(\"http://127.0.0.1:7863/\")\n",
    "result = client.predict(\n",
    "\timage=handle_file('https://raw.githubusercontent.com/gradio-app/gradio/main/test/test_files/bus.png'),\n",
    "\tapi_name=\"/predict\"\n",
    ")\n",
    "print(result)"
   ]
  }
 ],
 "metadata": {
  "colab": {
   "authorship_tag": "ABX9TyPWMnJ3XXzTHvdC7+386r9c",
   "mount_file_id": "1sY57yPDp3YPBbYKVgrClD6yWY1sNeDVg",
   "provenance": []
  },
  "kernelspec": {
   "display_name": "Python 3 (ipykernel)",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.13.5"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}
