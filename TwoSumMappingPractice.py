#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 19 10:43:39 2026

@author: angelinachen
"""

def twoSum(nums, target):
        """
        :type nums: List[int]
        :type target: int
        :rtype: List[int]
        """
    
        for i in nums:
            nums1 = nums 
            nums1.sort() 
            small_target = target - i 
            #Something to say not the one looking at 
            print(small_target) 
            if small_target in nums and nums1[0] != small_target and small_target != i: 
                return ([nums.index(small_target), nums.index(target-small_target)]) 
            else: 
                return ([nums.index(small_target),nums.index(small_target) + 1 ])
            
            
        


print(twoSum([2,7,11,15], 9)) #Output [0, 1] 

print(twoSum([3, 2, 4], 6)) #Output [1, 2] 

print(twoSum([3, 3], 6)) #Output [0, 1] 

print(twoSum([3, 2, 3], 6)) #Output [0, 2] 