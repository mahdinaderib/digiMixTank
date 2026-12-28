import wandb
import torch


def train_function( model,
                    train_loader,
                    val_loader,
                    criterion,
                    epochs=200,
                    lr=1e-3,
                    save_per=100,
                    device="cuda"):

    # scaler = torch.amp.GradScaler("cuda")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-5
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs
    )

    best_val = 1e9
    # Puts the logged losses of all models on the same scale; backprop is unaffected.
    report_scale = getattr(criterion, "report_scale", 1.0)

    for epoch in range(epochs):

        # ====================================================
        # TRAIN
        # ====================================================

        model.train()

        train_loss = 0.0

        # pbar = tqdm(train_loader)

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = model.loss(batch, criterion, device)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )


            train_loss += loss.item() * report_scale
            optimizer.step()

        scheduler.step()

        train_loss /= len(train_loader)
        if epoch%10==0:
            model.eval()

            val_loss = 0.0
            val_metrics_total = {name: 0.0 for name in criterion.loss_weights.keys()}
            with torch.no_grad():

                for  batch in val_loader:
                    loss, metrics = model.loss(batch, criterion, device)

                    val_loss += loss.item() * report_scale
                    for name, value in metrics.items():
                        val_metrics_total[name] += value

            val_loss /= len(val_loader)
            for name in val_metrics_total:
                val_metrics_total[name] /= len(val_loader)

            print(
                f"\nEpoch {epoch+1}/{epochs}"
                f"\nTrain Loss: {train_loss:.6f}"
                f"\nVal Loss:   {val_loss:.6f}"
                # f"\nLR:         {scheduler.get_last_lr()[0]:.2e}"
            )
            for name, value in val_metrics_total.items():
                if name in criterion.target_channels:
                    print(f"  - {name:10}: {value:.6f}")
                elif name in ["div", "grad"] and value>0:
                    print(f"  - {name:10}: {value:.6f}")
            

            try:  # works only if config.wandb_mode is online
                wandb.log({
                    "epoch": epoch,
                    "train/total_loss": train_loss,
                    "val/total_loss": val_loss,
                    **{f"val/{k}": v for k, v in val_metrics_total.items()}, # Log sub-metrics
                    "lr": scheduler.get_last_lr()[0]
                })
            except:
                pass


            if val_loss < best_val and epoch%save_per==0:

                best_val = val_loss
                model.save(epoch, 
                          optimizer.state_dict(), val_loss )

    model.save( optimizer_state_dict=optimizer.state_dict(),
                val_loss=val_loss )


