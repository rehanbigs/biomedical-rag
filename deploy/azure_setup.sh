#!/usr/bin/env bash
# One-time Azure setup. Run in Azure Cloud Shell (Bash):
#   curl -fsSL https://raw.githubusercontent.com/rehanbigs/biomedical-rag/main/deploy/azure_setup.sh -o setup.sh
#   less setup.sh      # read what you run
#   bash setup.sh
#
# Creates:
#   1. a resource group (one folder for everything, so `az group delete` removes it all)
#   2. a Container Apps environment (the managed cluster + log workspace)
#   3. the Container App, with a placeholder image; GitHub Actions deploys the real one
#   4. an identity GitHub Actions can log in as via OIDC: no password exists.
#      It may only touch this resource group (least privilege), and only a
#      workflow running on this repo's main branch can use it.
# Safe to re-run: every step checks or tolerates what already exists.
set -euo pipefail

# Student subscriptions restrict regions by Azure Policy. See yours with:
#   az policy assignment list --query "[].parameters" -o json
# This one allows swedencentral, uaenorth, eastasia, polandcentral, malaysiawest;
# uaenorth is the closest to Pakistan.
LOC=${LOC:-uaenorth}
RG=biomedical-rag-rg
ENV_NAME=biomedical-rag-env
APP=biomedical-rag
# The subject GitHub puts in this repo's OIDC tokens. The repo uses immutable
# subjects, which add the numeric owner and repo IDs so a later account or repo
# with the same name can't match. Print the exact prefix with:
#   gh api repos/rehanbigs/biomedical-rag/actions/oidc/customization/sub
SUBJECT_PREFIX=${SUBJECT_PREFIX:-repo:rehanbigs@116784666/biomedical-rag@1444556757}

echo "== providers and CLI extension"
az provider register -n Microsoft.App --wait
az provider register -n Microsoft.OperationalInsights --wait
az extension add --name containerapp --upgrade --only-show-errors

echo "== resource group, environment, app (region: $LOC)"
az group create -n "$RG" -l "$LOC" -o none
az containerapp env show -n "$ENV_NAME" -g "$RG" -o none 2>/dev/null \
  || az containerapp env create -n "$ENV_NAME" -g "$RG" -l "$LOC" -o none
# Scale to zero when idle (costs ~nothing), at most 1 replica (caps spend).
# 1 vCPU / 2 GiB because the app peaks at ~1 GB RAM (measured).
az containerapp show -n "$APP" -g "$RG" -o none 2>/dev/null \
  || az containerapp create -n "$APP" -g "$RG" --environment "$ENV_NAME" \
       --image mcr.microsoft.com/k8se/quickstart:latest --target-port 80 --ingress external \
       --cpu 1 --memory 2Gi --min-replicas 0 --max-replicas 1 -o none

echo "== identity for GitHub Actions (OIDC)"
SUB=$(az account show --query id -o tsv)
TENANT=$(az account show --query tenantId -o tsv)
APPID=$(az ad app list --display-name biomedical-rag-github --query "[0].appId" -o tsv)
[ -n "$APPID" ] || APPID=$(az ad app create --display-name biomedical-rag-github --query appId -o tsv)
az ad sp show --id "$APPID" -o none 2>/dev/null || az ad sp create --id "$APPID" -o none
# A new service principal takes a few seconds to replicate; retry until it's visible.
for i in 1 2 3 4 5 6; do
  az role assignment create --assignee "$APPID" --role Contributor \
     --scope "/subscriptions/$SUB/resourceGroups/$RG" -o none && break
  echo "   waiting for the identity to replicate..."; sleep 10
done
az ad app federated-credential create --id "$APPID" -o none --parameters "{
  \"name\": \"github-main\",
  \"issuer\": \"https://token.actions.githubusercontent.com\",
  \"subject\": \"$SUBJECT_PREFIX:ref:refs/heads/main\",
  \"audiences\": [\"api://AzureADTokenExchange\"]
}" 2>/dev/null || echo "   (federated credential already exists)"

URL=$(az containerapp show -n "$APP" -g "$RG" --query properties.configuration.ingress.fqdn -o tsv)
echo
echo "Done. Send these three lines back (they are IDs, not secrets):"
echo "AZURE_CLIENT_ID=$APPID"
echo "AZURE_TENANT_ID=$TENANT"
echo "AZURE_SUBSCRIPTION_ID=$SUB"
echo "Your app URL will be: https://$URL"
