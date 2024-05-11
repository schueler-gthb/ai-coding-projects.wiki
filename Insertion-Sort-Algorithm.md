[Gender.Wage.Gap.csv](https://github.com/schueler-gthb/ai-coding-projects/files/15283227/Gender.Wage.Gap.csv)

#Insertion sort algorithm for sorting the OECD 'Gender Wage Gap' dataset
from google.colab import files

uploaded = files.upload()

import pandas as pd
df = pd.read_csv('Gender Wage Gap.csv')
df

# Insertion sort by the third element in ascending order
def insertion_sort(arr):
    for i in range(1, len(arr)):
        key = arr[i]
        j = i - 1
        while j >= 0 and arr[j][2] > key[2]:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = key
    return arr

import csv
file = csv.reader(open('Gender Wage Gap.csv', 'r'))
rows = [row for row in file]

sorted_rows = [', '.join(row) + '\n' for row in insertion_sort(rows,6)]
with open('output.csv', 'w+') as f:
    f.writelines(sorted_rows)
pd.read_csv("output.csv")