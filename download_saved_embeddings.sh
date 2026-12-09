rm -r -f ./embedding_saves/$1
rsync -P -e ssh petschackm@spartan.hpc.unimelb.edu.au:/data/gpfs/projects/punim2163/knot-invariants/embedding_saves/$1 ./embedding_saves/$1