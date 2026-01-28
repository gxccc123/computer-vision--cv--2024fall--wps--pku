import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
import trimesh
import multiprocessing as mp
from tqdm import tqdm
from typing import Tuple

import os
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)


def normalize_disparity_map(disparity_map):
    '''Normalize disparity map for visualization 
    disparity should be larger than zero
    '''
    return np.maximum(disparity_map, 0.0) / (disparity_map.max() + 1e-10)


def visualize_disparity_map(disparity_map, gt_map, save_path=None):
    '''Visualize or save disparity map and compare with ground truth
    '''
    # Normalize disparity maps
    disparity_map = normalize_disparity_map(disparity_map)
    gt_map = normalize_disparity_map(gt_map)
    # Visualize or save to file
    if save_path is None:
        concat_map = np.concatenate([disparity_map, gt_map], axis=1)
        plt.imshow(concat_map, 'gray')
        plt.show()
    else:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        concat_map = np.concatenate([disparity_map, gt_map], axis=1)
        plt.imsave(save_path, concat_map, cmap='gray')


def task1_compute_disparity_map_simple(
    ref_img: np.ndarray,        # shape (H, W)
    sec_img: np.ndarray,        # shape (H, W)
    window_size: int, 
    disparity_range: Tuple[int, int],   # (min_disparity, max_disparity)
    matching_function: str      # can be 'SSD', 'SAD', 'normalized_correlation'
):
    '''Assume image planes are parallel to each other
    Compute disparity map using simple stereo system following the steps:
    1. For each row, scan all pixels in that row
    2. Generate a window for each pixel in ref_img
    3. Search for a disparity (d) within (min_disparity, max_disparity) in sec_img 
    4. Select the best disparity that minimize window difference between ref_img[row, col] and sec_img[row, col - d]
    '''
    disparity_map=np.zeros(ref_img.shape)
    for row in range(window_size//2,ref_img.shape[0]-window_size//2):
        for col in range(window_size//2+1,ref_img.shape[1]-window_size//2):
            # Generate window for ref_img[row, col]
            best_cost=float('inf')
            best_disparity=0
            window=ref_img[row-window_size//2:row+window_size//2+1, col-window_size//2:col+window_size//2+1]
            for d in range(disparity_range[0], disparity_range[1]):
                # Search for disparity in sec_img
                seccol=col-d
                if seccol<window_size or seccol>=ref_img.shape[1]-window_size:
                    continue
                sec_window = sec_img[row-window_size//2:row+window_size//2+1,col-d-window_size//2:col+window_size//2+1-d]
                # Compute cost between window and sec_window
                if matching_function == 'SSD':
                    cost = np.sum(np.square(window - sec_window))
                elif matching_function == 'SAD':
                    cost = np.sum(np.abs(window - sec_window))
                elif matching_function == 'normalized_correlation':
                    ref_normal = window - np.mean(window)
                    sec_normal = sec_window - np.mean(sec_window)
                    cost = -np.sum(ref_normal * sec_normal) / (np.sqrt(np.sum(ref_normal ** 2)) * np.sqrt(np.sum(sec_normal ** 2)) + 1e-6)
                else :
                    print("Invalid matching function")
                # Update best_disparity and best_cost
                if cost < best_cost:
                    best_cost = cost
                    best_disparity = d
            # Update disparity_map[row, col]
            disparity_map[row, col] = best_disparity

            
    return disparity_map

def task1_simple_disparity(ref_img, sec_img, gt_map, img_name='tsukuba'):
    '''Compute disparity maps for different settings
    '''
    window_sizes =  [3,5,7,9,11,13,15]  # Try different window sizes
    disparity_range = (0, 20)  # Determine appropriate disparity range
    matching_functions =[ 'SSD','SAD','normalized_correlation']  # Try different matching functions
    disparity_maps = []
    
    # Generate disparity maps for different settings
    for window_size in window_sizes:
        for matching_function in matching_functions:
            print(f"Computing disparity map for window_size={window_size}, disparity_range={disparity_range}, matching_function={matching_function}")
            disparity_map = task1_compute_disparity_map_simple(
                ref_img, sec_img, 
                window_size, disparity_range, matching_function)
            disparity_maps.append((disparity_map, window_size, matching_function, disparity_range))
            dmin, dmax = disparity_range
            visualize_disparity_map(
                disparity_map, gt_map, 
                save_path=f"output/task1_{img_name}_{window_size}_{dmin}_{dmax}_{matching_function}.png")
    return disparity_maps


def task2_compute_depth_map(disparity_map, baseline, focal_length):
    '''Compute depth map by z = fB / (x - x')
    Note that a disparity less or equal to zero should be ignored (set to zero) 
    '''
    #depth_map = focal_length * baseline / (disparity_map + 1e-10)
    #return depth_map
    pass

def task2_visualize_pointcloud(
    ref_img: np.ndarray,        # shape (H, W, 3) 
    disparity_map: np.ndarray,  # shape (H, W)
    save_path: str = 'output/task2_tsukuba.ply'
):
    '''Visualize 3D pointcloud from disparity map following the steps:
    1. Calculate depth map from disparity
    2. Set pointcloud's XY as image's XY and and pointcloud's Z as depth
    3. Set pointcloud's color as ref_img's color
    4. Save pointcloud to ply files for visualization. We recommend to open ply file with MeshLab
    5. Adjust the baseline and focal_length for better performance
    6. You may need to cut some outliers for better performance
    '''
    baseline = 100 * ((np.mean(disparity_map) / 86) ** 1.25)
    focal_length = 100 
    rows, cols = ref_img.shape[:2]
    threshold = np.mean(disparity_map) - np.std(disparity_map) * 0.8
    points = []
    colors = []
    for i in range(ref_img.shape[0]):
        for j in range(ref_img.shape[1]):
            if disparity_map[i][j] >=threshold:
                points.append([j,-i, -baseline * focal_length / disparity_map[i][j]])
                colors.append(ref_img[i][j])
    # Save pointcloud as ply file


    # Save pointcloud to ply file
    pointcloud = trimesh.PointCloud(points, colors)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    pointcloud.export(save_path, file_type='ply')


def task3_compute_disparity_map_dp(ref_image, sec_image):
    # 动态规划立体匹配

    ref_image = ref_image / 255
    sec_image = sec_image / 255
    disparity_map = np.zeros_like(ref_image, dtype=np.float32)
    rows, cols = ref_image.shape
    max_disparity = 20
    window = 5
    Occlusion = 0.8

    for row in range(window, rows - window):
        # 初始化视差代价矩阵
        cost_matrix = np.full((cols, cols), np.inf)
        for left_col in range(window, cols - window):
            left_patch = ref_image[row - window:row + window + 1, left_col - window:left_col + window + 1]
            for right_col in range(max(left_col - max_disparity, window), left_col + 1):
                right_patch = sec_image[row - window:row + window + 1, right_col - window:right_col + window + 1]
                cost_matrix[left_col][right_col] = np.sum((right_patch - left_patch) ** 2)
        
        # 动态规划找到最小代价路径
        path_matrix = np.zeros_like(cost_matrix)
        dp_cost = np.full_like(cost_matrix, np.inf)

        # 初始化第一行和第一列
        for col in range(cols):
            dp_cost[col][0] = dp_cost[0][col] = col * Occlusion

        # 填充dp_cost矩阵
        for x in range(1, cols):
            for y in range(1, cols):
                cost1 = dp_cost[x - 1][y - 1] + cost_matrix[x][y]
                cost2 = dp_cost[x][y - 1] + Occlusion
                cost3 = dp_cost[x - 1][y] + Occlusion
                dp_cost[x][y] = min(cost1, cost2, cost3)
                if dp_cost[x][y] == cost1:
                    path_matrix[x][y] = 1
                elif dp_cost[x][y] == cost2:
                    path_matrix[x][y] = 2
                else:
                    path_matrix[x][y] = 3

        left_col = cols - 1
        right_col = np.argmin(dp_cost[cols - 1])

        # 更新视差图
        while left_col > 0:
            direction = path_matrix[left_col][right_col]
            if direction == 1:
                disparity_map[row][left_col] = left_col - right_col
                left_col -= 1
                right_col -= 1
            elif direction == 2:
                disparity_map[row][left_col] = left_col - right_col
                right_col -= 1
            elif direction == 3:
                disparity_map[row][left_col] = 0
                left_col -= 1
            else:
                break

        # 填充遮挡区域
        for col in range(1, cols):
            if disparity_map[row][col] == 0:
                disparity_map[row][col] = disparity_map[row][col - 1]

    return disparity_map

def main(tasks): 
    import os
    print(os.path.exists('data/moebius1.png'))
    import os
    print(os.getcwd())
    # Read images and ground truth disparity maps
    moebius_img1 = cv2.imread("data/moebius1.png")
    moebius_img1_gray = cv2.cvtColor(moebius_img1, cv2.COLOR_BGR2GRAY)
    moebius_img2 = cv2.imread("data/moebius2.png")
    moebius_img2_gray = cv2.cvtColor(moebius_img2, cv2.COLOR_BGR2GRAY)
    moebius_gt = cv2.imread("data/moebius_gt.png", cv2.IMREAD_GRAYSCALE)

    tsukuba_img1 = cv2.imread("data/tsukuba1.jpg")
    tsukuba_img1_gray = cv2.cvtColor(tsukuba_img1, cv2.COLOR_BGR2GRAY)
    tsukuba_img2 = cv2.imread("data/tsukuba2.jpg")
    tsukuba_img2_gray = cv2.cvtColor(tsukuba_img2, cv2.COLOR_BGR2GRAY)
    tsukuba_gt = cv2.imread("data/tsukuba_gt.jpg", cv2.IMREAD_GRAYSCALE)
    
    # Task 0: Visualize cv2 Results
    
    if '0' in tasks:   
        # Compute disparity maps using cv2
        stereo = cv2.StereoBM.create(numDisparities=64, blockSize=15)
        moebius_disparity_cv2 = stereo.compute(moebius_img1_gray, moebius_img2_gray)
        visualize_disparity_map(moebius_disparity_cv2, moebius_gt)
        tsukuba_disparity_cv2 = stereo.compute(tsukuba_img1_gray, tsukuba_img2_gray)
        visualize_disparity_map(tsukuba_disparity_cv2, tsukuba_gt)
        
        if '2' in tasks:
            print('Running task2 with cv2 results ...')
            task2_visualize_pointcloud(tsukuba_img1, tsukuba_disparity_cv2, save_path='output/task2_tsukuba_cv2.ply')

    ######################################################################
    # Note. Running on moebius may take a long time with your own code   #
    # In this homework, you are allowed only to deal with tsukuba images #
    ######################################################################

    # Task 1: Simple Disparity Algorithm
    if '1' in tasks:
        print('Running task1 ...')
        disparity_maps = task1_simple_disparity(tsukuba_img1_gray, tsukuba_img2_gray, tsukuba_gt, img_name='tsukuba')
        
        #####################################################
        # If you want to run on moebius images,             #
        # parallelizing with multiprocessing is recommended #
        #####################################################
        # task1_simple_disparity(moebius_img1_gray, moebius_img2_gray, moebius_gt, img_name='moebius')
        
        if '2' in tasks:
            print('Running task2 with disparity maps from task1 ...')
            for (disparity_map, window_size, matching_function, disparity_range) in disparity_maps:
                dmin, dmax = disparity_range
                task2_visualize_pointcloud(
                    tsukuba_img1, disparity_map, 
                    save_path=f'output/task2_tsukuba_{window_size}_{dmin}_{dmax}_{matching_function}.ply')
    if '3' in tasks:
        print('----------------- Task 3 -----------------')
        tsukuba_disparity_dp = task3_compute_disparity_map_dp(tsukuba_img1_gray, tsukuba_img2_gray)
        visualize_disparity_map(tsukuba_disparity_dp, tsukuba_gt, save_path='output/task3_tsukuba_32.png')
        
        if '2' in tasks:
            print('Running task2 with disparity maps from task3 ...')
            task2_visualize_pointcloud(tsukuba_img1, tsukuba_disparity_dp, save_path='output/task2_tsukuba_dp_32.ply')

if __name__ == '__main__':
    # Set tasks to run
    parser = argparse.ArgumentParser(description='Homework 4')
    parser.add_argument('--tasks', type=str, default='32')
    args = parser.parse_args()

    main(args.tasks)
