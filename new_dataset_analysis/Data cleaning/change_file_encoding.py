from pathlib import Path

import pandas as pd


def read_csv_auto(file_path):
    """
    自动尝试多种编码读取 CSV 文件，优先使用韩文 CSV 常见编码。
    """
    encodings = ["cp949", "euc-kr", "utf-8-sig", "utf-8", "gb18030"]

    for enc in encodings:
        try:
            df = pd.read_csv(file_path, encoding=enc)
            print(f"读取成功：{file_path.name}，编码：{enc}")
            return df
        except UnicodeDecodeError:
            print(f"编码失败：{file_path.name}，编码：{enc}")
            continue

    raise ValueError(f"所有常见编码都读取失败：{file_path.name}")


def convert_one_file(file_path, output_folder):
    """
    读取一个 CSV 文件，并另存为 UTF-8-SIG CSV 和 Excel 文件。
    """
    print("=" * 80)
    print(f"正在处理文件：{file_path.name}")

    df = read_csv_auto(file_path)

    print("原始前5行：")
    print(df.head())

    output_csv = output_folder / f"{file_path.stem}_fixed.csv"
    output_xlsx = output_folder / f"{file_path.stem}.xlsx"

    df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    df.to_excel(output_xlsx, index=False)

    print("已保存：")
    print(output_csv)
    print(output_xlsx)


if __name__ == "__main__":
    # CSV 文件位于项目根目录；当前脚本位于 new_dataset_analysis 子目录。
    project_root = Path(__file__).resolve().parent.parent.parent
    input_folder = project_root / "raw_dataset"

    # 输出文件夹
    output_folder = project_root / "fixed_output"
    output_folder.mkdir(exist_ok=True)

    # 明确读取这两个文件
    file_list = sorted(input_folder.glob("*.csv"))
    if not file_list:
        raise FileNotFoundError(f"No CSV files found in: {input_folder}")

    for file_path in file_list:
        if file_path.exists():
            convert_one_file(file_path, output_folder)
        else:
            print(f"文件不存在：{file_path}")
