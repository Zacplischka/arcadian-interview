#!/usr/bin/env python3
"""CLI tool to query the keyword ChromaDB."""
import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from src.vector_store import KeywordVectorStore


def list_clusters(store):
    """List all clusters with counts."""
    all_kw = store.get_all_keywords()
    clusters = {}
    for k in all_kw:
        name = k.get('cluster_name', 'Unknown')
        if name not in clusters:
            clusters[name] = {'count': 0, 'id': k.get('cluster_id')}
        clusters[name]['count'] += 1

    print(f"\n{'ID':<4} {'Cluster Name':<40} {'Keywords':>8}")
    print("-" * 56)
    for name, info in sorted(clusters.items(), key=lambda x: x[1]['count'], reverse=True):
        print(f"{info['id']:<4} {name:<40} {info['count']:>8}")
    print(f"\nTotal: {len(all_kw)} keywords in {len(clusters)} clusters")


def show_cluster(store, cluster_name, limit=20):
    """Show keywords in a cluster, sorted by opportunity."""
    all_kw = store.get_all_keywords()
    matches = [k for k in all_kw if cluster_name.lower() in k.get('cluster_name', '').lower()]

    if not matches:
        print(f"No cluster matching '{cluster_name}'")
        return

    cluster = matches[0]['cluster_name']
    desc = matches[0].get('cluster_description', '')
    keywords = [k for k in all_kw if k.get('cluster_name') == cluster]
    keywords = sorted(keywords, key=lambda x: x.get('opportunity_score', 0), reverse=True)[:limit]

    print(f"\n=== {cluster} ===")
    print(f"{desc}\n")
    print(f"{'Keyword':<50} {'Score':>8} {'Impressions':>12}")
    print("-" * 72)
    for k in keywords:
        kw = k['keyword'][:48] + '..' if len(k['keyword']) > 50 else k['keyword']
        print(f"{kw:<50} {k.get('opportunity_score', 0):>8.2f} {k.get('total_impressions', 0):>12}")


def top_opportunities(store, limit=20):
    """Show top opportunity keywords."""
    all_kw = store.get_all_keywords()
    top = sorted(all_kw, key=lambda x: x.get('opportunity_score', 0), reverse=True)[:limit]

    print(f"\n=== Top {limit} Opportunities ===\n")
    print(f"{'Keyword':<40} {'Score':>8} {'Cluster':<30}")
    print("-" * 80)
    for k in top:
        kw = k['keyword'][:38] + '..' if len(k['keyword']) > 40 else k['keyword']
        cluster = k.get('cluster_name', '')[:28] + '..' if len(k.get('cluster_name', '')) > 30 else k.get('cluster_name', '')
        print(f"{kw:<40} {k.get('opportunity_score', 0):>8.2f} {cluster:<30}")


def search_keywords(store, query, limit=10):
    """Semantic search for keywords."""
    from src.embedding_service import EmbeddingService

    api_key = os.getenv('VOYAGE_API_KEY')
    if not api_key:
        print("Error: VOYAGE_API_KEY not set in .env")
        return

    embed = EmbeddingService(api_key=api_key)
    query_vec = embed.get_embeddings([query])[0]
    results = store.search(query_vec, n_results=limit)

    print(f"\n=== Search: '{query}' ===\n")
    print(f"{'Keyword':<45} {'Score':>8} {'Cluster':<25}")
    print("-" * 80)
    for r in results:
        kw = r['keyword'][:43] + '..' if len(r['keyword']) > 45 else r['keyword']
        cluster = r.get('cluster_name', '')[:23] + '..' if len(r.get('cluster_name', '')) > 25 else r.get('cluster_name', '')
        print(f"{kw:<45} {r.get('opportunity_score', 0):>8.2f} {cluster:<25}")


def find_keyword(store, keyword):
    """Find a specific keyword and show details."""
    all_kw = store.get_all_keywords()
    matches = [k for k in all_kw if keyword.lower() in k['keyword'].lower()][:10]

    if not matches:
        print(f"No keywords matching '{keyword}'")
        return

    print(f"\n=== Found {len(matches)} matches ===\n")
    for k in matches:
        print(f"Keyword: {k['keyword']}")
        print(f"  Cluster: {k.get('cluster_name')} (ID: {k.get('cluster_id')})")
        print(f"  Opportunity Score: {k.get('opportunity_score')}")
        print(f"  Impressions: {k.get('total_impressions')}")
        print(f"  Clicks: {k.get('total_clicks')}")
        print(f"  Avg Position: {k.get('avg_position')}")
        print(f"  Avg CTR: {k.get('avg_ctr')}")
        print()


def main():
    parser = argparse.ArgumentParser(description='Query keyword ChromaDB')
    subparsers = parser.add_subparsers(dest='command', help='Commands')

    # clusters
    subparsers.add_parser('clusters', help='List all clusters')

    # cluster <name>
    p = subparsers.add_parser('cluster', help='Show keywords in a cluster')
    p.add_argument('name', help='Cluster name (partial match)')
    p.add_argument('-n', '--limit', type=int, default=20, help='Number of results')

    # top
    p = subparsers.add_parser('top', help='Show top opportunities')
    p.add_argument('-n', '--limit', type=int, default=20, help='Number of results')

    # search <query>
    p = subparsers.add_parser('search', help='Semantic search')
    p.add_argument('query', help='Search query')
    p.add_argument('-n', '--limit', type=int, default=10, help='Number of results')

    # find <keyword>
    p = subparsers.add_parser('find', help='Find specific keyword')
    p.add_argument('keyword', help='Keyword to find (partial match)')

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    store = KeywordVectorStore()

    if args.command == 'clusters':
        list_clusters(store)
    elif args.command == 'cluster':
        show_cluster(store, args.name, args.limit)
    elif args.command == 'top':
        top_opportunities(store, args.limit)
    elif args.command == 'search':
        search_keywords(store, args.query, args.limit)
    elif args.command == 'find':
        find_keyword(store, args.keyword)


if __name__ == '__main__':
    main()
