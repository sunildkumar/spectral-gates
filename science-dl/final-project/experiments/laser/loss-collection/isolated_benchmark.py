import json, os, statistics, sys, time
from pathlib import Path
import torch
from transformers import AutoTokenizer
project = Path('science-dl/final-project').resolve()
sys.path.insert(0, str(project / 'vendor/laser/src'))
from intervention_qwen3_counterfact import answer_tokens, answer_nll, load_data, padded_inputs
assert os.environ['CUDA_VISIBLE_DEVICES'] == '0' and torch.cuda.device_count() == 1
torch.manual_seed(0)
examples, split = load_data('.build/laser/counterfact.json')
tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B-Base', revision='da87bfb608c14b7cf20ba1ce41287e8de496c0cd', local_files_only=True)
encoded = [answer_tokens(tok, x['question'], x['answer']) for x in examples[:32]]
ids, _ = padded_inputs([p+t for p,t,_ in encoded], tok.eos_token_id, torch.device('cuda:0'), left=False)
logits = torch.randn(32, ids.shape[1], len(tok), device='cuda:0', dtype=torch.float32)
@torch.inference_mode()
def collect(batched):
    losses=[]
    for i,(p,t,_) in enumerate(encoded):
        n=len(p)+len(t)
        loss=answer_nll(logits[i:i+1,:n],ids[i:i+1,:n],len(p))
        losses.append(loss if batched else float(loss))
    return torch.stack(losses).tolist() if batched else losses
for _ in range(20):
    assert collect(False)==collect(True)
records=[]
for repeat in range(8):
    for batched in ([False,True] if repeat%2==0 else [True,False]):
        torch.cuda.synchronize()
        started=time.perf_counter()
        for _ in range(100): result=collect(batched)
        torch.cuda.synchronize()
        records.append({'batched_transfer':batched,'repeat':repeat,'seconds_per_collection':(time.perf_counter()-started)/100})
        assert result==collect(not batched)
medians={str(b):statistics.median(r['seconds_per_collection'] for r in records if r['batched_transfer']==b) for b in (False,True)}
summary={'scope':'Isolated CE and scalar collection only; synthetic FP32 logits with the real first 32 calibration token shapes; excludes model forward/generation/tokenization/IO', 'batch_size':32,'vocab_size':len(tok),'sequence_width':ids.shape[1], 'repeats':8,'iterations_per_repeat':100,'all_loss_values_exact':True,'median_seconds':{'reference':medians['False'],'candidate':medians['True']},'speedup':medians['False']/medians['True'],'runs':records}
Path('.build/laser/loss-collection/isolated-loss-collection.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k!='runs'},indent=2))
