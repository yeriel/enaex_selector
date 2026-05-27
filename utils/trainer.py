import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

def train_model(model, train_loader, val_loader, epochs=100, lr=1e-3, device='cuda', save_path='best_model.pth'):
    """
    Bucle de entrenamiento con métricas (F1-Score) y OneCycleLR (Warmup + Cosine Decay).
    """
    print(f"Iniciando entrenamiento en: {device}")
    model = model.to(device)
    
    # 1. Configuración de Pérdida y Optimizador
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    
    # 2. Configuración del Scheduler: OneCycleLR (Warmup + Cosine Decay)
    # pct_start=0.1 significa que el 10% del entrenamiento (primeras 10 épocas) será de Warmup.
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, 
        max_lr=lr,                                 # El punto más alto al que llegará el LR
        steps_per_epoch=len(train_loader),         # Cuántos batches hay por época
        epochs=epochs,                             # Total de épocas
        pct_start=0.1,                             # 10% de Warmup
        anneal_strategy='cos',                     # Descenso en curva Coseno
        div_factor=25.0,                           # El LR inicial será max_lr / 25
        final_div_factor=10000.0                   # El LR final será enano (casi 0)
    )
    
    best_val_f1 = 0.0

    for epoch in range(epochs):
        # Obtenemos el LR actual para mostrarlo en consola
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\n" + "="*50)
        print(f"--- ÉPOCA {epoch+1}/{epochs} | Current LR: {current_lr:.6f} ---")
        
        # ==========================================
        # FASE DE ENTRENAMIENTO
        # ==========================================
        model.train()
        train_loss = 0.0
        
        train_preds_all = []
        train_labels_all = []
        
        loop_train = tqdm(train_loader, desc="Entrenando", leave=False)
        for inputs, labels in loop_train:
            inputs = inputs.to(device)
            labels = labels.to(device).float().unsqueeze(1) 
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            # ¡IMPORTANTE! El scheduler avanza en cada BATCH, no en cada época
            scheduler.step()
            
            train_loss += loss.item() * inputs.size(0)
            
            preds = torch.round(torch.sigmoid(outputs))
            train_preds_all.extend(preds.detach().cpu().numpy())
            train_labels_all.extend(labels.cpu().numpy())
            
            loop_train.set_postfix(loss=loss.item())

        epoch_train_loss = train_loss / len(train_loader.dataset)
        train_acc = np.mean(np.array(train_preds_all) == np.array(train_labels_all))
        train_prec = precision_score(train_labels_all, train_preds_all, zero_division=0)
        train_rec = recall_score(train_labels_all, train_preds_all, zero_division=0)
        train_f1 = f1_score(train_labels_all, train_preds_all, zero_division=0)
        
        # ==========================================
        # FASE DE VALIDACIÓN
        # ==========================================
        model.eval()
        val_loss = 0.0
        
        val_preds_all = []
        val_labels_all = []
        
        with torch.no_grad():
            loop_val = tqdm(val_loader, desc="Validando ", leave=False)
            for inputs, labels in loop_val:
                inputs = inputs.to(device)
                labels = labels.to(device).float().unsqueeze(1)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * inputs.size(0)
                
                preds = torch.round(torch.sigmoid(outputs))
                val_preds_all.extend(preds.cpu().numpy())
                val_labels_all.extend(labels.cpu().numpy())

        epoch_val_loss = val_loss / len(val_loader.dataset)
        val_acc = np.mean(np.array(val_preds_all) == np.array(val_labels_all))
        val_prec = precision_score(val_labels_all, val_preds_all, zero_division=0)
        val_rec = recall_score(val_labels_all, val_preds_all, zero_division=0)
        val_f1 = f1_score(val_labels_all, val_preds_all, zero_division=0)

        # Imprimimos los resultados
        print(f"[Train] Loss: {epoch_train_loss:.4f} | Acc: {train_acc:.4f} | Prec: {train_prec:.4f} | Rec: {train_rec:.4f} | F1: {train_f1:.4f}")
        print(f"[Valid] Loss: {epoch_val_loss:.4f} | Acc: {val_acc:.4f} | Prec: {val_prec:.4f} | Rec: {val_rec:.4f} | F1: {val_f1:.4f}")

        # Guardamos el mejor modelo basado en F1-Score
        if val_f1 > best_val_f1:
            print(f"⭐ ¡Nuevo mejor F1-Score en validación! ({best_val_f1:.4f} --> {val_f1:.4f}). Guardando pesos...")
            best_val_f1 = val_f1
            torch.save(model.state_dict(), save_path)

    print("\n" + "="*50)
    print(f"✅ Entrenamiento completado. Mejor F1-Score de validación: {best_val_f1:.4f}")
    print(f"Modelo guardado en: {os.path.abspath(save_path)}")
    
    return model