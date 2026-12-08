from scipy.io import loadmat

def load_mat(file_path):
    data = loadmat(file_path)
    labels = data["obb"]
    print(labels)
    
def read_obb_txt(file_path):
    obbs = []
    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or any(c.isalpha() for c in line):
                continue
            values = list(map(float, line.strip().split()))
            if len(values) == 15:
                obbs.append({
                  "center": values[0:3],
                  "axis1": values[3:6],
                  "axis2": values[6:9],
                  "axis3": values[9:12],
                  "extends": values[12:15]
                  })
            elif len(values) == 12:
                obbs.append({
                  "center": values[0:3],
                  "axis1": values[3:6],
                  "axis2": values[6:9],
                  "extents": values[9:12]
                  })
            else:
                print(len(values))
    print(obbs)
    return obbs    

    
if __name__ == "__main__":
    file_path = "PartNet/Bag/obbs/13205.obb"
    # load_mat(file_path)
    read_obb_txt(file_path)