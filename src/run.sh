# sudo apt install -y tmux
tmux_name=cat_monitor
tmux new -s $tmux_name || tmux attach -t $tmux_name

cd /mnt/DiskRepo/cat_monitor
./.venv/bin/python ./src/main.py >> log.log 2>&1

# ctrl+b,d
# tmux attach -t cat_monitor 


