# Makefile for MentorEval dataset repo
# Provides dataset processing and upload commands

.PHONY: help dataset upload-hf dataset-workflow asap asap2 mohler ellipse arasag ptasag2018 clean venv install install-requirements venv-clean venv-activate venv-shell stats check-datasets

help:
	@echo "MentorEval Dataset - Available Commands:"
	@echo ""
	@echo "🐍 Environment:"
	@echo "  make venv         - Create venv and install requirements"
	@echo "  make install      - Install requirements in existing venv"
	@echo "  make install-requirements - Install only requirements.txt"
	@echo "  make venv-clean   - Remove the venv folder"
	@echo ""
	@echo "📊 Dataset Processing:"
	@echo "  make dataset          - Process all datasets"
	@echo "  make upload-hf        - Upload processed dataset to Hugging Face Hub"
	@echo "  make dataset-workflow - Process datasets and upload to HF"
	@echo "  make asap|asap2|mohler|ellipse|arasag|ptasag2018 - Process individual dataset"
	@echo ""
	@echo "📈 Inspection:"
	@echo "  make check-datasets - Check for expected processed files"
	@echo "  make stats          - Print combined dataset stats (mentoreval.parquet)"

# Helpers
PY := python3
ifeq ($(OS),Windows_NT)
	PY := python
endif

# Dataset processing target
dataset:
	@echo "🔄 Processing all datasets using unified script..."
	@$(PY) scripts/process_datasets.py
	@echo "✅ All datasets processed successfully!"

# Upload dataset to Hugging Face Hub
upload-hf:
	@echo "🚀 Uploading dataset to Hugging Face Hub..."
	@$(PY) scripts/data_upload_hf.py
	@echo "✅ Dataset uploaded to Hugging Face Hub successfully!"

# Individual dataset processing targets
asap:
	@echo "🔄 Processing ASAP dataset..."
	@$(PY) scripts/process_datasets.py --datasets asap
	@echo "🔄 Combining all processed datasets..."
	@$(PY) -c "import sys; sys.path.append('scripts'); from process_datasets import combine_all_datasets; combine_all_datasets(['asap','asap2','mohler','ellipse','arasag','ptasag2018'])"
	@echo "✅ ASAP dataset processed and combined!"

asap2:
	@echo "🔄 Processing ASAP2 dataset..."
	@$(PY) scripts/process_datasets.py --datasets asap2
	@echo "🔄 Combining all processed datasets..."
	@$(PY) -c "import sys; sys.path.append('scripts'); from process_datasets import combine_all_datasets; combine_all_datasets(['asap','asap2','mohler','ellipse','arasag','ptasag2018'])"
	@echo "✅ ASAP2 dataset processed and combined!"

mohler:
	@echo "🔄 Processing Mohler dataset..."
	@$(PY) scripts/process_datasets.py --datasets mohler
	@echo "🔄 Combining all processed datasets..."
	@$(PY) -c "import sys; sys.path.append('scripts'); from process_datasets import combine_all_datasets; combine_all_datasets(['asap','asap2','mohler','ellipse','arasag','ptasag2018'])"
	@echo "✅ Mohler dataset processed and combined!"

ellipse:
	@echo "🔄 Processing ELLIPSE dataset..."
	@$(PY) scripts/process_datasets.py --datasets ellipse
	@echo "🔄 Combining all processed datasets..."
	@$(PY) -c "import sys; sys.path.append('scripts'); from process_datasets import combine_all_datasets; combine_all_datasets(['asap','asap2','mohler','ellipse','arasag','ptasag2018'])"
	@echo "✅ ELLIPSE dataset processed and combined!"

arasag:
	@echo "🔄 Processing ARASAG dataset..."
	@$(PY) scripts/process_datasets.py --datasets arasag
	@echo "🔄 Combining all processed datasets..."
	@$(PY) -c "import sys; sys.path.append('scripts'); from process_datasets import combine_all_datasets; combine_all_datasets(['asap','asap2','mohler','ellipse','arasag','ptasag2018'])"
	@echo "✅ ARASAG dataset processed and combined!"

ptasag2018:
	@echo "🔄 Processing PTASAG2018 dataset..."
	@$(PY) scripts/process_datasets.py --datasets ptasag2018
	@echo "🔄 Combining all processed datasets..."
	@$(PY) -c "import sys; sys.path.append('scripts'); from process_datasets import combine_all_datasets; combine_all_datasets(['asap','asap2','mohler','ellipse','arasag','ptasag2018'])"
	@echo "✅ PTASAG2018 dataset processed and combined!"

# Complete dataset workflow: process and upload to HF
dataset-workflow: dataset upload-hf
	@echo "🎉 Dataset processing and upload workflow finished!"

clean:
	@echo "🧹 Cleaning up processed dataset files..."
	@rm -rf data/processed/
	@rm -f data/mentoreval.parquet
	@echo "✅ Cleanup completed!"

# Create venv and install deps
venv:
	@echo "🐍 Creating virtual environment..."
	@$(PY) -m venv venv 2>/dev/null || python -m venv venv
	@echo "📦 Installing requirements..."
	@if [ -x "venv/bin/pip" ]; then \
		venv/bin/pip install -r requirements.txt; \
	elif [ -x "venv/Scripts/pip.exe" ]; then \
		venv/Scripts/pip.exe install -r requirements.txt; \
	elif [ -x "venv/Scripts/pip" ]; then \
		venv/Scripts/pip install -r requirements.txt; \
	else \
		echo "❌ Could not find venv pip. Ensure Python venv was created."; exit 1; \
	fi
	@echo "✅ venv ready with requirements installed!"

install:
	@echo "📦 Installing requirements..."
	@if [ -x "venv/bin/pip" ]; then \
		venv/bin/pip install -r requirements.txt; \
	elif [ -x "venv/Scripts/pip.exe" ]; then \
		venv/Scripts/pip.exe install -r requirements.txt; \
	elif [ -x "venv/Scripts/pip" ]; then \
		venv/Scripts/pip install -r requirements.txt; \
	else \
		echo "❌ Could not find venv pip. Create venv first with: make venv"; exit 1; \
	fi
	@echo "✅ Requirements installed!"

install-requirements: install

venv-clean:
	@echo "🗑 Removing venv..."
	@rm -rf venv
	@echo "✅ venv removed"

venv-activate:
	@if [ -f "venv/bin/activate" ]; then \
		echo "Run: source venv/bin/activate"; \
	elif [ -f "venv/Scripts/Activate.ps1" ]; then \
		echo "Run in PowerShell: .\\venv\\Scripts\\Activate.ps1"; \
	elif [ -f "venv/Scripts/activate" ]; then \
		echo "Run in cmd.exe: .\\venv\\Scripts\\activate"; \
	else \
		echo "venv not found. Create it with: make venv"; \
	fi

venv-shell:
	@if [ -f "venv/bin/activate" ]; then \
		echo "Launching subshell with venv activated..."; \
		bash -i -c 'source venv/bin/activate && exec bash -i'; \
	else \
		echo "venv not found or not a Linux/WSL shell. Use: make venv-activate"; \
	fi

check-datasets:
	@echo "🔍 Checking dataset files..."
	@if [ -f "data/mentoreval.parquet" ]; then echo "✅ Combined dataset found"; else echo "❌ Combined dataset missing"; fi
	@if [ -d "data/processed/asap" ] && [ -f "data/processed/asap/asap_processed.parquet" ]; then echo "✅ ASAP processed files found"; else echo "❌ ASAP processed files missing"; fi
	@if [ -d "data/processed/asap2" ] && [ -f "data/processed/asap2/asap2_processed.parquet" ]; then echo "✅ ASAP2 processed files found"; else echo "❌ ASAP2 processed files missing"; fi
	@if [ -d "data/processed/mohler" ] && [ -f "data/processed/mohler/mohler_processed.parquet" ]; then echo "✅ Mohler processed files found"; else echo "❌ Mohler processed files missing"; fi
	@if [ -d "data/processed/ellipse" ] && [ -f "data/processed/ellipse/ellipse_processed.parquet" ]; then echo "✅ ELLIPSE processed files found"; else echo "❌ ELLIPSE processed files missing"; fi
	@if [ -d "data/processed/arasag" ] && [ -f "data/processed/arasag/arasag_processed.parquet" ]; then echo "✅ ARASAG processed files found"; else echo "❌ ARASAG processed files missing"; fi
	@if [ -d "data/processed/ptasag2018" ] && [ -f "data/processed/ptasag2018/ptasag2018_processed.parquet" ]; then echo "✅ PTASAG2018 processed files found"; else echo "❌ PTASAG2018 processed files missing"; fi

stats:
	@echo "📊 Dataset Statistics:"
	@if [ -f "data/mentoreval.parquet" ]; then \
		echo "Combined Dataset:"; \
		$(PY) -c "import pandas as pd; df=pd.read_parquet('data/mentoreval.parquet'); print(f'  Total samples: {len(df):,}'); print(f'  Datasets: {df['"'"'dataset'"'"'].nunique()}'); print(f'  Exercise sets: {df['"'"'exercise_set'"'"'].nunique()}'); print('  By dataset:'); print(df['"'"'dataset'"'"'].value_counts().to_string())"; \
	else \
		echo "❌ Combined dataset not found. Run 'make dataset' first."; \
	fi

