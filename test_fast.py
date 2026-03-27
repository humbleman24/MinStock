
import time
print('Importing...')
from minmodel.data.joint_market import JointSequenceDataset
print('Imported.')
start = time.time()
print('Running...')
dataset = JointSequenceDataset('data/raw/baostock_5m_qfq', sequence_length=5)
print('Done.', len(dataset), 'time:', time.time()-start)

