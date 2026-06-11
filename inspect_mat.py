import scipy.io as sio

mat = sio.loadmat(r"D:\handwritten-ocr\data\raw\IIIT5K-Word_V3.0\IIIT5K\traindata.mat")
key = "traindata"
data = mat[key][0]

# print first 3 entries raw
for i in range(3):
    entry = data[i]
    print(f"--- Entry {i} ---")
    print(f"  dtype fields : {entry.dtype.names}")
    for field in entry.dtype.names:
        print(f"  {field} : {entry[field]}")