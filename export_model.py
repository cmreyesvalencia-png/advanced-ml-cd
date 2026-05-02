import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import os
import warnings

# Disable warnings
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
warnings.filterwarnings('ignore')

def export_model_to_onnx():
    print("=" * 50)
    print("Starting Model Export")
    print("=" * 50)
    
    # Create webapp directory if it doesn't exist
    os.makedirs("webapp", exist_ok=True)
    
    try:
        # Step 1: Download model
        print("\n[1/3] Downloading model from Hugging Face...")
        model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        print("[OK] Model downloaded successfully")
        
        # Step 2: Save model in PyTorch format (simpler, more reliable)
        print("\n[2/3] Saving model in PyTorch format...")
        
        # Save the full model
        torch.save(model, "webapp/model_full.pt")
        print("[OK] Full model saved as: webapp/model_full.pt")
        
        # Save just the state dict (weights only, smaller file)
        torch.save(model.state_dict(), "webapp/model_weights.pt")
        print("[OK] Model weights saved as: webapp/model_weights.pt")
        
        # Save tokenizer
        tokenizer.save_pretrained("webapp/tokenizer")
        print("[OK] Tokenizer saved in: webapp/tokenizer/")
        
        print("\n[3/3] Verification...")
        
        # Verify files were created
        files_created = []
        if os.path.exists("webapp/model_full.pt"):
            size = os.path.getsize("webapp/model_full.pt") / (1024 * 1024)
            files_created.append(f"model_full.pt ({size:.2f} MB)")
        if os.path.exists("webapp/model_weights.pt"):
            size = os.path.getsize("webapp/model_weights.pt") / (1024 * 1024)
            files_created.append(f"model_weights.pt ({size:.2f} MB)")
        if os.path.exists("webapp/tokenizer"):
            files_created.append("tokenizer/")
        
        print(f"[OK] Files created: {', '.join(files_created)}")
        
        print("\n" + "=" * 50)
        print("Export completed successfully!")
        print("=" * 50)
        print("\nYou can now start the Flask app with:")
        print("  cd webapp")
        print("  python app.py")
        
    except Exception as e:
        print(f"\n[ERROR] Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    export_model_to_onnx()
