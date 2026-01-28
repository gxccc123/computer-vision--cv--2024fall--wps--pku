import numpy as np
import os

def cross_correlation_2d(image, kernel):

    if len(image.shape) == 3:
        h, w, c = image.shape
        result = np.zeros_like(image)
        for i in range(c):
            result[:, :, i] = cross_correlation_2d(image[:, :, i], kernel)
        return result
    h, w = image.shape
    kh, kw = kernel.shape
    pad_h = kh
    pad_w = kw
    new_img = np.zeros((h + kh * 2, w + kw * 2))
    new_img[kh:h + kh, kw:w + kw] = image
    answer = np.zeros_like(image)

    for i in range(h):
        for j in range(w):
            area = new_img[i:i + kh, j:j + kw]
            answer[i, j] = np.sum(area * kernel)
    return answer

def convolve_2d(image, kernel):

    kernel = np.flip(kernel)
    return cross_correlation_2d(image, kernel)

def gaussian_blur_kernel_2d(kernel_size, sigma):

    kernel = np.zeros((kernel_size, kernel_size))
    k = kernel_size 

    for i in range(kernel_size):
        for j in range(kernel_size):
            x = i - k
            y = j - k
            kernel[i, j] = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    kernel /= np.sum(kernel)
    return kernel

def low_pass_filter(image, kernel_size, sigma):
 
    kernel = gaussian_blur_kernel_2d(kernel_size, sigma)
    return convolve_2d(image, kernel)

def image_subsampling(image, s):
    return image[::s, ::s]

def gaussian_pyramid(image):
    pyramid = [image]
    current_image = image
    for _ in range(1, 4):
        blurred_image = low_pass_filter(current_image, kernel_size=5, sigma=2.5)
        downsampled_image = image_subsampling(blurred_image, s=2)
        pyramid.append(downsampled_image)
        current_image = downsampled_image
    return pyramid

if __name__ == '__main__':
    from PIL import Image
    import matplotlib.pyplot as plt
    import os
    import os

    script_dir = os.path.dirname(os.path.abspath(__file__))

    os.chdir(script_dir)

    print(os.getcwd())

    # Load the input image using a relative path
    img = Image.open("1.png").convert('RGB')
    img = np.array(img)

    # Construct the Gaussian pyramid
    pyramid_images = gaussian_pyramid(img)

    # Save the images in the pyramid using relative paths

    for i, p_img in enumerate(pyramid_images):
       
        plt.imsave(f'pyramid_level_{i}.png', p_img.astype(np.uint8))
