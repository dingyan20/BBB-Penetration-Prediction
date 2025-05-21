from flask import Flask, request, jsonify, Response
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv
from torch.nn import Parameter, Linear

app = Flask(__name__)

# Load data and model
# TODO: Replace with actual graph.pt loading. Using placeholder due to env issues.
# data = torch.load('../graph.pt') # Assuming graph.pt is in the root directory

# Define the Net class structure
class Net(torch.nn.Module):
    def __init__(self, dim1, dim2, dim3, dropout):
        super(Net, self).__init__()
        self.gene_emb = Parameter(torch.randn(4264, 1613)) # Values from original rgcn.py
        self.conv1 = RGCNConv(1613, dim1, 4) # num_relations = 4
        self.conv2 = RGCNConv(dim1, dim2, 4) # num_relations = 4
        self.lin1 = Linear(dim2, dim3)
        self.lin2 = Linear(dim3, 2) # Outputting 2 classes
        self.dropout = dropout

    def forward(self, x, edge_index, edge_type):
        x = torch.cat((x, self.gene_emb), dim=0)
        x = F.relu(self.conv1(x, edge_index, edge_type))
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index, edge_type))
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.relu(self.lin1(x))
        # emb = x # Embedding not directly used by predict, but part of original model
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.lin2(x)
        return F.log_softmax(x, dim=-1) # Return log_softmax as in original

# Initialize the model
# Hyperparameters from rgcn.py
dim1 = 1340
dim2 = 920
dim3 = 740
dropout = 0.645 
model = Net(dim1, dim2, dim3, dropout)

# TODO: Replace with actual model loading. Using placeholder due to env issues.
# model.load_state_dict(torch.load('../rgcn_model_final.pt')) # Assuming rgcn_model_final.pt is in the root
model.eval()

# Load drug list
drug_df = pd.read_csv('../drug_list_all.csv') # Assuming drug_list_all.csv is in the root

@app.route('/molecule_image', methods=['GET'])
def molecule_image():
    smiles = request.args.get('smiles')
    if not smiles:
        return jsonify({"error": "SMILES string is required"}), 400

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return jsonify({"error": "Invalid SMILES string"}), 400

    drawer = rdMolDraw2D.MolDraw2DSVG(300, 300)
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()

    return Response(svg, mimetype='image/svg+xml')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data_json = request.get_json()
        if not data_json or 'smiles' not in data_json:
            return jsonify({"error": "SMILES string is required in JSON body"}), 400
        
        input_smiles = data_json['smiles']

        # Search for SMILES in the DataFrame
        drug_row = drug_df[drug_df['CanonicalSMILES'] == input_smiles]

        if not drug_row.empty:
            # SMILES found, simulate prediction
            # drug_idx = drug_row.index[0] # Not used in placeholder
            
            # TODO: Actual prediction with model(data.x, data.edge_index, data.edge_type)
            # For now, using placeholder tensor
            # out = model(data.x, data.edge_index, data.edge_type)
            # prediction_log_softmax = out[drug_idx].unsqueeze(0) 
            
            # Dummy log_softmax output
            prediction_log_softmax = torch.tensor([[0.7, 0.3]]) 
            predicted_class = prediction_log_softmax.argmax(dim=-1).item()
            probability = prediction_log_softmax.exp()[0, predicted_class].item()

            return jsonify({
                'smiles': input_smiles,
                'found_in_database': True,
                'predicted_class': predicted_class,
                'probability': probability,
                'message': 'Prediction successful (simulated).'
            }), 200
        else:
            # SMILES not found
            return jsonify({
                'smiles': input_smiles,
                'found_in_database': False,
                'message': 'SMILES string not found in the model\'s database.'
            }), 404

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
