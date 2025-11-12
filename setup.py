dir_name = input("project name: ")
dir_name = dir_name.strip().replace(" ", "-").lower()
import os

os.system(f"uv init {dir_name}")
