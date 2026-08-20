"""
Script to create customer_purchase_prediction_project.zip containing all project deliverables.
"""

import os
import zipfile

def zip_project(project_dir, output_zip_path):
    print(f"Bundling project from: {project_dir}")
    print(f"Output ZIP location: {output_zip_path}")
    
    # Items to exclude
    exclude_dirs = {'__pycache__', '.git', '.ipynb_checkpoints', 'venv', '.venv'}
    exclude_exts = {'.pyc', '.pyo', '.zip'}
    
    with zipfile.ZipFile(output_zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(project_dir):
            # Exclude unwanted directories
            dirs[:] = [d for d in dirs if d not in exclude_dirs]
            
            for file in files:
                if any(file.endswith(ext) for ext in exclude_exts):
                    continue
                # Skip the zip file itself if created inside project dir
                if file == os.path.basename(output_zip_path):
                    continue
                    
                full_path = os.path.join(root, file)
                rel_path = os.path.relpath(full_path, project_dir)
                
                # Zip inside root folder 'customer_purchase_prediction'
                arcname = os.path.join('customer_purchase_prediction', rel_path)
                zipf.write(full_path, arcname)
                
    zip_size_mb = os.path.getsize(output_zip_path) / (1024 * 1024)
    print(f"ZIP creation successful! File size: {zip_size_mb:.2f} MB")

if __name__ == '__main__':
    project_dir = os.path.dirname(os.path.abspath(__file__))
    output_zip = os.path.join(project_dir, 'customer_purchase_prediction_project.zip')
    zip_project(project_dir, output_zip)
