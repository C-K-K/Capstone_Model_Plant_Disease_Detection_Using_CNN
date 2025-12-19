import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    accuracy_score,
    precision_recall_fscore_support,
    top_k_accuracy_score
)
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import pandas as pd
from datetime import datetime
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.drawing.image import Image as XLImage

# Configuration
IMG_SIZE = 224
BATCH_SIZE = 32
MODEL_PATH = 'plant_disease_model.h5'
CLASS_INDICES_PATH = 'class_indices.json'

# Dataset paths
VALID_DIR = r"plant dataset\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)\valid"
TEST_DIR = r"plant dataset\test\test"

def load_model_and_classes():
    """Load trained model and classes"""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    
    if not os.path.exists(CLASS_INDICES_PATH):
        raise FileNotFoundError(f"Class indices file not found: {CLASS_INDICES_PATH}")
    
    print(f"Loading model from {MODEL_PATH}...")
    model = keras.models.load_model(MODEL_PATH)
    
    with open(CLASS_INDICES_PATH, 'r') as f:
        class_indices = json.load(f)
    
    reverse_class_indices = {v: k for k, v in class_indices.items()}
    
    return model, class_indices, reverse_class_indices

def get_data_generator(data_dir):
    """data generator"""
    if not os.path.exists(data_dir):
        return None
    
    datagen = ImageDataGenerator(rescale=1./255)
    generator = datagen.flow_from_directory(
        data_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    return generator

def get_predictions(model, generator):
    """predictions labels"""
    print(f"  Generating predictions for {generator.samples} samples...")
    y_pred_probs = model.predict(generator, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = generator.classes
    
    return y_true, y_pred, y_pred_probs

def format_class_name(class_name):
    """Format class name"""
    if '___' in class_name:
        plant, disease = class_name.split('___')
        return f"{plant.replace('_', ' ').title()} - {disease.replace('_', ' ').title()}"
    return class_name.replace('_', ' ').title()

def create_confusion_matrix_plot(cm, class_names):
    """Create confusion matrix plot."""
    fig = plt.figure(figsize=(20, 18))
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(cm_normalized, annot=False, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Normalized Count'})
    
    plt.title('Confusion Matrix (Normalized)', fontsize=16, pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=90, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    
    filename = 'temp_confusion_matrix.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    return filename

def create_per_class_metrics_plot(metrics_df):
    """Create per-class metrics plot."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    metrics_df_sorted = metrics_df.sort_values('F1-Score', ascending=True)
    
    axes[0].barh(range(len(metrics_df_sorted)), metrics_df_sorted['Precision'], color='skyblue')
    axes[0].set_yticks(range(len(metrics_df_sorted)))
    axes[0].set_yticklabels(metrics_df_sorted['Class'], fontsize=8)
    axes[0].set_xlabel('Precision', fontsize=10)
    axes[0].set_title('Precision per Class', fontsize=12)
    axes[0].set_xlim(0, 1.0)
    axes[0].grid(axis='x', alpha=0.3)
    
    axes[1].barh(range(len(metrics_df_sorted)), metrics_df_sorted['Recall'], color='lightcoral')
    axes[1].set_yticks(range(len(metrics_df_sorted)))
    axes[1].set_yticklabels(metrics_df_sorted['Class'], fontsize=8)
    axes[1].set_xlabel('Recall', fontsize=10)
    axes[1].set_title('Recall per Class', fontsize=12)
    axes[1].set_xlim(0, 1.0)
    axes[1].grid(axis='x', alpha=0.3)
    
    axes[2].barh(range(len(metrics_df_sorted)), metrics_df_sorted['F1-Score'], color='lightgreen')
    axes[2].set_yticks(range(len(metrics_df_sorted)))
    axes[2].set_yticklabels(metrics_df_sorted['Class'], fontsize=8)
    axes[2].set_xlabel('F1-Score', fontsize=10)
    axes[2].set_title('F1-Score per Class', fontsize=12)
    axes[2].set_xlim(0, 1.0)
    axes[2].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    filename = 'temp_per_class_metrics.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    return filename

def create_top_k_accuracy_plot(y_true, y_pred_probs, class_names):
    """Create top-k accuracy plot."""
    k_values = range(1, min(11, len(class_names) + 1))
    top_k_accuracies = []
    
    for k in k_values:
        acc = top_k_accuracy_score(y_true, y_pred_probs, k=k)
        top_k_accuracies.append(acc)
    
    fig = plt.figure(figsize=(10, 6))
    plt.plot(k_values, top_k_accuracies, marker='o', linewidth=2, markersize=8, color='#2E86AB')
    plt.xlabel('k', fontsize=12)
    plt.ylabel('Top-k Accuracy', fontsize=12)
    plt.title('Top-k Accuracy Score', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.05)
    
    for k, acc in zip(k_values, top_k_accuracies):
        plt.text(k, acc + 0.02, f'{acc:.3f}', ha='center', fontsize=9)
    
    plt.tight_layout()
    filename = 'temp_top_k_accuracy.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    return filename, top_k_accuracies

def create_dataset_comparison_plot(valid_metrics, test_metrics, combined_metrics):
    """Create dataset comparison plot."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    if test_metrics:
        datasets = ['Validation', 'Test', 'Combined']
        accuracies = [valid_metrics['accuracy'], test_metrics['accuracy'], combined_metrics['accuracy']]
        precisions = [valid_metrics['precision'], test_metrics['precision'], combined_metrics['precision']]
        recalls = [valid_metrics['recall'], test_metrics['recall'], combined_metrics['recall']]
        f1s = [valid_metrics['f1'], test_metrics['f1'], combined_metrics['f1']]
    else:
        datasets = ['Validation', 'Combined']
        accuracies = [valid_metrics['accuracy'], combined_metrics['accuracy']]
        precisions = [valid_metrics['precision'], combined_metrics['precision']]
        recalls = [valid_metrics['recall'], combined_metrics['recall']]
        f1s = [valid_metrics['f1'], combined_metrics['f1']]
    
    colors = ['#A8DADC', '#457B9D', '#1D3557'][:len(datasets)]
    
    axes[0, 0].bar(datasets, accuracies, color=colors)
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].set_title('Overall Accuracy Comparison')
    axes[0, 0].set_ylim(0, 1.0)
    axes[0, 0].grid(axis='y', alpha=0.3)
    for i, v in enumerate(accuracies):
        axes[0, 0].text(i, v + 0.02, f'{v:.4f}', ha='center', fontsize=10)
    
    axes[0, 1].bar(datasets, precisions, color=colors)
    axes[0, 1].set_ylabel('Precision')
    axes[0, 1].set_title('Macro Precision Comparison')
    axes[0, 1].set_ylim(0, 1.0)
    axes[0, 1].grid(axis='y', alpha=0.3)
    for i, v in enumerate(precisions):
        axes[0, 1].text(i, v + 0.02, f'{v:.4f}', ha='center', fontsize=10)
    
    axes[1, 0].bar(datasets, recalls, color=colors)
    axes[1, 0].set_ylabel('Recall')
    axes[1, 0].set_title('Macro Recall Comparison')
    axes[1, 0].set_ylim(0, 1.0)
    axes[1, 0].grid(axis='y', alpha=0.3)
    for i, v in enumerate(recalls):
        axes[1, 0].text(i, v + 0.02, f'{v:.4f}', ha='center', fontsize=10)
    
    axes[1, 1].bar(datasets, f1s, color=colors)
    axes[1, 1].set_ylabel('F1-Score')
    axes[1, 1].set_title('Macro F1-Score Comparison')
    axes[1, 1].set_ylim(0, 1.0)
    axes[1, 1].grid(axis='y', alpha=0.3)
    for i, v in enumerate(f1s):
        axes[1, 1].text(i, v + 0.02, f'{v:.4f}', ha='center', fontsize=10)
    
    plt.tight_layout()
    filename = 'temp_dataset_comparison.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    return filename

def style_excel_workbook(writer, summary, metrics_df, class_report_lines, top_k_data):
    """Apply styling to the Excel file."""
    workbook = writer.book
    
    # Define styles
    header_fill = PatternFill(start_color='4472C4', end_color='4472C4', fill_type='solid')
    header_font = Font(bold=True, color='FFFFFF', size=12)
    title_font = Font(bold=True, size=14, color='4472C4')
    border = Border(
        left=Side(style='thin'),
        right=Side(style='thin'),
        top=Side(style='thin'),
        bottom=Side(style='thin')
    )
    
    # Style Summary sheet
    if 'Summary' in workbook.sheetnames:
        ws = workbook['Summary']
        ws.column_dimensions['A'].width = 35
        ws.column_dimensions['B'].width = 20
        
        # Title
        ws['A1'].font = Font(bold=True, size=16, color='4472C4')
        ws['A1'].alignment = Alignment(horizontal='left', vertical='center')
        
        # Headers
        for cell in ws[3]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center', vertical='center')
            cell.border = border
        
        # Data rows
        for row in range(4, ws.max_row + 1):
            for col in ['A', 'B']:
                cell = ws[f'{col}{row}']
                cell.border = border
                cell.alignment = Alignment(horizontal='left' if col == 'A' else 'right', vertical='center')
    
    # Style Per-Class Metrics sheet
    if 'Per-Class Metrics' in workbook.sheetnames:
        ws = workbook['Per-Class Metrics']
        ws.column_dimensions['A'].width = 50
        for col in ['B', 'C', 'D', 'E']:
            ws.column_dimensions[col].width = 15
        
        # Headers
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center', vertical='center')
            cell.border = border
        
        # Data rows
        for row in range(2, ws.max_row + 1):
            for col in ['A', 'B', 'C', 'D', 'E']:
                cell = ws[f'{col}{row}']
                cell.border = border
                if col == 'A':
                    cell.alignment = Alignment(horizontal='left', vertical='center')
                else:
                    cell.alignment = Alignment(horizontal='center', vertical='center')
                    # Color code F1-scores
                    if col == 'D':
                        try:
                            value = float(cell.value)
                            if value >= 0.95:
                                cell.fill = PatternFill(start_color='C6EFCE', end_color='C6EFCE', fill_type='solid')
                            elif value < 0.80:
                                cell.fill = PatternFill(start_color='FFC7CE', end_color='FFC7CE', fill_type='solid')
                        except:
                            pass
    
    # Style Classification Report sheet
    if 'Classification Report' in workbook.sheetnames:
        ws = workbook['Classification Report']
        ws.column_dimensions['A'].width = 100
        for row in range(1, ws.max_row + 1):
            ws[f'A{row}'].alignment = Alignment(horizontal='left', vertical='top', wrap_text=False)
            ws[f'A{row}'].font = Font(name='Courier New', size=9)
    
    # Style Top-K Accuracy sheet
    if 'Top-K Accuracy' in workbook.sheetnames:
        ws = workbook['Top-K Accuracy']
        ws.column_dimensions['A'].width = 15
        ws.column_dimensions['B'].width = 20
        
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center', vertical='center')
            cell.border = border
        
        for row in range(2, ws.max_row + 1):
            for col in ['A', 'B']:
                cell = ws[f'{col}{row}']
                cell.border = border
                cell.alignment = Alignment(horizontal='center', vertical='center')

def evaluate_and_generate_excel():
    """generate Excel file"""
    print("=" * 70)
    print("Plant Disease Detection - Generating Excel Evaluation Report")
    print("=" * 70)
    
    # Load model
    model, class_indices, reverse_class_indices = load_model_and_classes()
    
    num_classes = len(class_indices)
    class_names = [reverse_class_indices[i] for i in range(num_classes)]
    formatted_class_names = [format_class_name(name) for name in class_names]
    
    # Collect predictions
    all_y_true = []
    all_y_pred = []
    all_y_pred_probs = []
    
    valid_metrics = {}
    test_metrics = None
    
    # Validation set
    print("\nProcessing Validation Set...")
    if os.path.exists(VALID_DIR):
        valid_gen = get_data_generator(VALID_DIR)
        y_true_valid, y_pred_valid, y_pred_probs_valid = get_predictions(model, valid_gen)
        
        valid_metrics['accuracy'] = accuracy_score(y_true_valid, y_pred_valid)
        valid_metrics['precision'], valid_metrics['recall'], valid_metrics['f1'], _ = precision_recall_fscore_support(
            y_true_valid, y_pred_valid, average='macro', zero_division=0
        )
        valid_metrics['samples'] = len(y_true_valid)
        
        all_y_true.append(y_true_valid)
        all_y_pred.append(y_pred_valid)
        all_y_pred_probs.append(y_pred_probs_valid)
    
    # Test set
    print("\nProcessing Test Set...")
    if os.path.exists(TEST_DIR):
        test_gen = get_data_generator(TEST_DIR)
        if test_gen:
            y_true_test, y_pred_test, y_pred_probs_test = get_predictions(model, test_gen)
            
            test_metrics = {}
            test_metrics['accuracy'] = accuracy_score(y_true_test, y_pred_test)
            test_metrics['precision'], test_metrics['recall'], test_metrics['f1'], _ = precision_recall_fscore_support(
                y_true_test, y_pred_test, average='macro', zero_division=0
            )
            test_metrics['samples'] = len(y_true_test)
            
            all_y_true.append(y_true_test)
            all_y_pred.append(y_pred_test)
            all_y_pred_probs.append(y_pred_probs_test)
    
    # Combine results
    y_true_combined = np.concatenate(all_y_true)
    y_pred_combined = np.concatenate(all_y_pred)
    y_pred_probs_combined = np.concatenate(all_y_pred_probs)
    
    print("\nCalculating Metrics...")
    
    # Calculate all metrics
    overall_accuracy = accuracy_score(y_true_combined, y_pred_combined)
    top3_acc = top_k_accuracy_score(y_true_combined, y_pred_probs_combined, k=3)
    top5_acc = top_k_accuracy_score(y_true_combined, y_pred_probs_combined, k=5)
    
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true_combined, y_pred_combined, average='macro', zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true_combined, y_pred_combined, average='weighted', zero_division=0
    )
    
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_combined, y_pred_combined, average=None, zero_division=0
    )
    
    metrics_df = pd.DataFrame({
        'Class': formatted_class_names,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'Support': support.astype(int)
    })
    
    class_report = classification_report(
        y_true_combined, y_pred_combined, 
        target_names=formatted_class_names,
        digits=4,
        zero_division=0
    )
    
    summary = {
        'Metric': [
            'Overall Accuracy',
            'Top-3 Accuracy',
            'Top-5 Accuracy',
            '',
            'Macro Precision',
            'Macro Recall',
            'Macro F1-Score',
            '',
            'Weighted Precision',
            'Weighted Recall',
            'Weighted F1-Score',
            '',
            'Number of Classes',
            'Total Samples',
            'Validation Samples',
            'Test Samples',
            '',
            'Evaluation Date'
        ],
        'Value': [
            f'{overall_accuracy:.4f}',
            f'{top3_acc:.4f}',
            f'{top5_acc:.4f}',
            '',
            f'{precision_macro:.4f}',
            f'{recall_macro:.4f}',
            f'{f1_macro:.4f}',
            '',
            f'{precision_weighted:.4f}',
            f'{recall_weighted:.4f}',
            f'{f1_weighted:.4f}',
            '',
            str(num_classes),
            str(len(y_true_combined)),
            str(valid_metrics.get('samples', 0)),
            str(test_metrics['samples'] if test_metrics else 0),
            '',
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ]
    }
    
    summary_df = pd.DataFrame(summary)
    
    print("\nGenerating Visualizations...")
    
    # Generate all plots
    cm = confusion_matrix(y_true_combined, y_pred_combined)
    
    combined_metrics = {
        'accuracy': overall_accuracy,
        'precision': precision_macro,
        'recall': recall_macro,
        'f1': f1_macro
    }
    
    confusion_img = create_confusion_matrix_plot(cm, formatted_class_names)
    per_class_img = create_per_class_metrics_plot(metrics_df)
    comparison_img = create_dataset_comparison_plot(valid_metrics, test_metrics, combined_metrics)
    topk_img, top_k_accuracies = create_top_k_accuracy_plot(y_true_combined, y_pred_probs_combined, class_names)
    
    # Create Top-K DataFrame
    k_values = list(range(1, min(11, num_classes + 1)))
    topk_df = pd.DataFrame({
        'k': k_values,
        'Top-k Accuracy': top_k_accuracies
    })
    
    print("\nGenerating Excel File...")
    
    # Create Excel file
    output_file = 'evaluation_report.xlsx'
    
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        # Write Summary sheet
        summary_df.to_excel(writer, sheet_name='Summary', index=False, startrow=1)
        
        # Write Per-Class Metrics
        metrics_df_sorted = metrics_df.sort_values('F1-Score', ascending=False)
        metrics_df_sorted.to_excel(writer, sheet_name='Per-Class Metrics', index=False)
        
        # Write Top-K Accuracy
        topk_df.to_excel(writer, sheet_name='Top-K Accuracy', index=False)
        
        # Write Classification Report
        class_report_lines = class_report.split('\n')
        report_df = pd.DataFrame({'Classification Report': class_report_lines})
        report_df.to_excel(writer, sheet_name='Classification Report', index=False, header=False)
        
        # Add title to Summary sheet
        workbook = writer.book
        ws = workbook['Summary']
        ws['A1'] = 'Plant Disease Detection - Evaluation Report'
        
        # Style the workbook
        style_excel_workbook(writer, summary, metrics_df, class_report_lines, topk_df)
    
    # Reload workbook to add images
    print("\nAdding Visualizations to Excel...")
    workbook = load_workbook(output_file)
    
    # Add Visualizations sheet
    if 'Visualizations' not in workbook.sheetnames:
        vis_sheet = workbook.create_sheet('Visualizations')
    else:
        vis_sheet = workbook['Visualizations']
    
    vis_sheet.column_dimensions['A'].width = 100
    
    # Add images
    row = 1
    vis_sheet.cell(row=row, column=1, value='Dataset Comparison')
    vis_sheet.cell(row=row, column=1).font = Font(bold=True, size=14, color='4472C4')
    row += 1
    
    img1 = XLImage(comparison_img)
    img1.width = 700
    img1.height = 500
    vis_sheet.add_image(img1, f'A{row}')
    row += 30
    
    vis_sheet.cell(row=row, column=1, value='Top-K Accuracy')
    vis_sheet.cell(row=row, column=1).font = Font(bold=True, size=14, color='4472C4')
    row += 1
    
    img2 = XLImage(topk_img)
    img2.width = 600
    img2.height = 400
    vis_sheet.add_image(img2, f'A{row}')
    row += 25
    
    vis_sheet.cell(row=row, column=1, value='Per-Class Performance Metrics')
    vis_sheet.cell(row=row, column=1).font = Font(bold=True, size=14, color='4472C4')
    row += 1
    
    img3 = XLImage(per_class_img)
    img3.width = 700
    img3.height = 600
    vis_sheet.add_image(img3, f'A{row}')
    row += 40
    
    vis_sheet.cell(row=row, column=1, value='Confusion Matrix')
    vis_sheet.cell(row=row, column=1).font = Font(bold=True, size=14, color='4472C4')
    row += 1
    
    img4 = XLImage(confusion_img)
    img4.width = 900
    img4.height = 800
    vis_sheet.add_image(img4, f'A{row}')
    
    workbook.save(output_file)
    
    # Clean up temporary image files
    for img_file in [confusion_img, per_class_img, comparison_img, topk_img]:
        if os.path.exists(img_file):
            os.remove(img_file)
    
    print("\n" + "=" * 70)
    print(f"Excel Evaluation Report Generated")
    print("=" * 70)
    print(f"\nReport saved as: {output_file}")
    print(f"\nSummary:")
    print(f"  Overall Accuracy: {overall_accuracy*100:.2f}%")
    print(f"  Top-3 Accuracy:   {top3_acc*100:.2f}%")
    print(f"  Macro F1-Score:   {f1_macro:.4f}")
    print(f"  Total Samples:    {len(y_true_combined):,}")
    print(f"\nSheets in Excel file:")
    print(f"  1. Summary - Overall metrics")
    print(f"  2. Per-Class Metrics - Detailed class performance")
    print(f"  3. Top-K Accuracy - Top-k accuracy scores")
    print(f"  4. Classification Report - Full classification report")
    print(f"  5. Visualizations - All charts and plots")
    print("\n" + "=" * 70)

if __name__ == "__main__":
    try:
        evaluate_and_generate_excel()
    except Exception as e:
        print(f"\nError during evaluation: {e}")
        import traceback
        traceback.print_exc()

