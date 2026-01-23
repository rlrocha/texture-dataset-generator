
import argparse
import joblib
import os
import cv2
import numpy as np
from glob import glob

def parse_args():
    
    parser = argparse.ArgumentParser(description='Script to build bag of visual words histogram.')

    # Arguments
    parser.add_argument('-d', '--data_path', help='path to data', type=str, default='data')
    parser.add_argument('-b', '--bag_path', help='path to bag of visual words', type=str, default='bag.pkl')
    parser.add_argument('-o', '--output_path', help='path to output histogram dataset', type=str, default='hist.npz')

    args = parser.parse_args()
    
    return args

if __name__ == "__main__":

    args = parse_args()

    data_path = args.data_path
    bag_path = args.bag_path
    output_path = args.output_path

    file_prefix_list = ['*.jpg', '*.png', '*.jpeg', '*.bmp']

    bag = joblib.load(bag_path)

    vocab_size = len(set(bag.labels_)) # how many words there are in the bag

    category = sorted(glob(os.path.join(data_path, "*")), key=len) # retrieves directories inside root path

    sift = cv2.SIFT_create()

    # First we need to mount the histogram vector containing the images from all
    # categories 
    # Counting number of images
    num_images = 0
    for c in category:
        
        for file_prefix in file_prefix_list:
            num_images += len(glob(os.path.join(c, file_prefix)))

    print(f"Generating feature histograms for {num_images} images.")

    hist_vector = np.zeros((num_images, vocab_size)) # will hold all histograms from all images
    hist_pos = 0 # var that points to next position to be filled in hist_vector
    y = []

    j = 0 # Label
    # Now, we iterate through the images in the categories calculating the histograms
    # for each image using the bag of features, filling the histogram vector and target/label
    # vector
    for c in category:
        print("Category:", c)
        
        c_imgs = []
        for file_prefix in file_prefix_list:
            c_imgs.extend(glob(os.path.join(c, file_prefix)))

        for i in c_imgs:
            print("Image", hist_pos+1, "of", num_images)

            curr_img = cv2.imread(i, 0)
            kp_i, des_i = sift.detectAndCompute(curr_img, None)
            
            # mounts histogram for current image
            hist_i = np.zeros(vocab_size, dtype=np.float32)
            word_vector = bag.predict(np.asarray(des_i, dtype=float)) # uses the bag of words to find which cluster this descriptor best fit
            
            # for each unique word
            for word in np.unique(word_vector):
                res = list(word_vector).count(word) # count the number of word in word_vector
                hist_i[word] = res # increments histogram for that word

            # normalizes histogram
            cv2.normalize(hist_i, hist_i, norm_type=cv2.NORM_L2)

            hist_vector[hist_pos] = hist_i # puts current histogram into hist_vector 
            y.append(j) # append current category label to the targets
            hist_pos += 1
            
        j+=1
    
    y = np.asarray(y)
    X = np.asarray(hist_vector)

    np.savez(output_path, X=X, y=y)
