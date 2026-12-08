import json
import glob
import os

def generate_list(file_path, list_dict):
    print(file_path)
    with open(file_path, "r") as f:
        lines = json.load(f)
        for line in lines:
            cate = line.split("/")[0]
            index = line.split("/")[-1].split(".")[0]
            if cate not in list_dict.keys():
                list_dict[cate] = [index]
            else:
                list_dict[cate].append(index)
    return list_dict
    
def write_file(output_folder, cate, list_dict, train_file, test_file):
    """
    Generate .lst files per category from list_dict
    Inputs:
      output_folder: the new .lst files
      list_dict: {cate: index}
      train_file: cate_train.lst
      test_file: cate_val.lst
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    train_list = [line.strip() for line in open(train_file)]
    test_list = [line.strip() for line in open(test_file)]
    all_files = train_list + test_list
    cate_list = []
    for file in all_files:
        index = file.split(".")[0].split("_")[-2]
        if index in list_dict[cate]:
            cate_list.append(file)
    output_file = os.path.join(output_folder, str(cate)+".list")
    with open(output_file, "w") as f:
        for file in cate_list:
            f.writelines(str(file))
            f.writelines("\n")

    
if __name__ == "__main__":
    list_dict = {}
    data_files = glob.glob("/mnt/sde1/xiaoqianruan/PointCLIP_V2-main/zeroshot_seg/data/shapenet_part_seg_hdf5_data/test*_id2file.json")
    for data_file in data_files:
        generate_list(data_file, list_dict)
    output_folder = "/mnt/sde1/xiaoqianruan/ZeroShape2/data/ShapeNetPart/test"
    input_folder = "/mnt/sde1/xiaoqianruan/ZeroShape2/data/ShapeNetPart/lists/"
    for cate in list_dict.keys():
        train_file = os.path.join(input_folder, str(cate)+"_train.list")
        test_file = os.path.join(input_folder, str(cate)+"_val.list")
        write_file(output_folder, cate, list_dict, train_file, test_file)